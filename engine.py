import numpy as np
import tensorflow as tf


@tf.keras.utils.register_keras_serializable(package="Valley", name="Valley")
class LegacyValley(tf.keras.layers.Layer):
    """Original sine/cosine/power/exponential activation (multiplier 5)."""

    def call(self, inputs):
        x = tf.convert_to_tensor(inputs)
        two = tf.constant(2.0, dtype=x.dtype)
        sech_x = tf.exp(tf.math.log(two) + x - tf.nn.softplus(two * x))
        return 5 * (x**3 * tf.tanh(x) * sech_x)

    def get_config(self):
        return super().get_config()


# Must match the custom layer used when training the saved model.
@tf.keras.utils.register_keras_serializable(package="ValleyLog")
class Valley(tf.keras.layers.Layer):
    def call(self, inputs):
        x = tf.convert_to_tensor(inputs)
        two = tf.constant(2.0, dtype=x.dtype)
        sech_x = tf.exp(tf.math.log(two) + x - tf.nn.softplus(two * x))
        return 10 * (x**3 * tf.tanh(x) * sech_x)

    def get_config(self):
        return super().get_config()


@tf.keras.utils.register_keras_serializable(package="ValleyLog")
class PINNLayerNormalization(tf.keras.layers.LayerNormalization):
    """Last-axis normalization with an explicit differentiable variance."""

    def call(self, inputs):
        mean = tf.reduce_mean(inputs, axis=-1, keepdims=True)
        centered = inputs - mean
        variance = tf.reduce_mean(tf.square(centered), axis=-1, keepdims=True)
        normalized = centered * tf.math.rsqrt(
            variance + tf.cast(self.epsilon, inputs.dtype)
        )
        if self.scale:
            normalized = normalized * self.gamma
        if self.center:
            normalized = normalized + self.beta
        return normalized


@tf.keras.utils.register_keras_serializable(package="ValleyLog")
class LogScaledHardInitialConditions(tf.keras.layers.Layer):
    """Decode the log-space correction to the physical sinh prediction."""

    def __init__(self, log_limit=8.0, use_log_correction=True, **kwargs):
        super().__init__(**kwargs)
        self.log_limit = float(log_limit)
        self.use_log_correction = bool(use_log_correction)
        if self.log_limit <= 0:
            raise ValueError("log_limit must be positive")

    def call(self, inputs):
        features, raw_correction = inputs
        x = features[:, 0:1]
        a = features[:, 1:2]
        z = a * x

        if self.use_log_correction:
            # Smooth bound avoids exponential overflow.
            limit = tf.cast(self.log_limit, z.dtype)
            log_correction = limit * tf.tanh(raw_correction / limit)
            correction = tf.exp(log_correction) / tf.cast(6.0, z.dtype)
        else:
            correction = raw_correction

        # Both paths preserve u(0)=0, u_x(0)=a and u_xx(0)=0.
        return z + z * tf.square(z) * correction

    def get_config(self):
        config = super().get_config()
        config.update({
            "log_limit": self.log_limit,
            "use_log_correction": self.use_log_correction,
        })
        return config


@tf.keras.utils.register_keras_serializable(package="ValleyLog")
class LogScaledExponentialGain(tf.keras.layers.Layer):
    """Learn g=log(u/A), with g(0)=0 and a smooth finite log bound."""

    def __init__(self, log_limit=8.0, **kwargs):
        super().__init__(**kwargs)
        self.log_limit = float(log_limit)
        if not np.isfinite(self.log_limit) or self.log_limit <= 0:
            raise ValueError("log_limit must be finite and positive.")

    def call(self, inputs):
        features, raw_gain = inputs
        x = features[:, 0:1]
        limit = tf.cast(self.log_limit, raw_gain.dtype)
        return limit * tf.tanh(x * raw_gain / limit)

    def get_config(self):
        return {**super().get_config(), "log_limit": self.log_limit}


@tf.keras.utils.register_keras_serializable(package="ValleyLog")
class ExponentialFromLogGain(tf.keras.layers.Layer):
    """Decode physical u=A*exp(g); coefficient sign and zero are supported."""

    def call(self, inputs):
        features, log_gain = inputs
        coefficient = features[:, 2:3]
        return coefficient * tf.exp(log_gain)

    def get_config(self):
        return super().get_config()


class JacobianPINNEngine:

    # --------------------------------------------------------
    # 1. Initialize engine and load models
    # --------------------------------------------------------

    def __init__(
        self,
        sine_model_path,
        cosine_model_path,
        power_model_path,
        exponential_model_path,
        dtype=tf.float64,
        *,
        sinh_model_path=None,
        custom_objects=None
    ):

        self.DTYPE = dtype

        # Older checkpoints saved this layer as "Valley>Valley". Their
        # custom objects must be supplied to every legacy load, not just sinh.
        # Legacy training used multiplier 5; sinh training used multiplier 10.
        # For another legacy activation, pass its original class as
        # custom_objects={"Valley": OriginalValley} (or "Valley>Valley").
        supplied_objects = dict(custom_objects or {})
        legacy_valley = supplied_objects.get(
            "Valley>Valley", supplied_objects.get("Valley", LegacyValley)
        )
        legacy_custom_objects = {
            "Valley": legacy_valley,
            "Valley>Valley": legacy_valley,
            "ValleyLog>Valley": Valley,
            "PINNLayerNormalization": PINNLayerNormalization,
            "ValleyLog>PINNLayerNormalization": PINNLayerNormalization,
            "LogScaledExponentialGain": LogScaledExponentialGain,
            "ValleyLog>LogScaledExponentialGain": LogScaledExponentialGain,
            "ExponentialFromLogGain": ExponentialFromLogGain,
            "ValleyLog>ExponentialFromLogGain": ExponentialFromLogGain,
            **supplied_objects,
        }

        self.sine_model = tf.keras.models.load_model(
            sine_model_path,
            custom_objects=legacy_custom_objects,
            compile=False
        )

        self.power_model = tf.keras.models.load_model(
            power_model_path,
            custom_objects=legacy_custom_objects,
            compile=False
        )

        self.exponential_model = tf.keras.models.load_model(
            exponential_model_path,
            custom_objects=legacy_custom_objects,
            compile=False
        )

        self.cosine_model = tf.keras.models.load_model(
            cosine_model_path,
            custom_objects=legacy_custom_objects,
            compile=False
        )

        # ----------------------------------------------------
        # Function-family registry
        #
        # This avoids a long if/elif chain later.
        # ----------------------------------------------------

        # Sinh model takes [x, a]; amplitude is applied by _sinh_derivative.
        self.sinh_model = None
        if sinh_model_path is not None:
            self.sinh_model = tf.keras.models.load_model(
                sinh_model_path,
                custom_objects={
                    "Valley": Valley,
                    "ValleyLog>Valley": Valley,
                    "PINNLayerNormalization": PINNLayerNormalization,
                    "ValleyLog>PINNLayerNormalization": PINNLayerNormalization,
                    "LogScaledHardInitialConditions": LogScaledHardInitialConditions,
                    "ValleyLog>LogScaledHardInitialConditions": LogScaledHardInitialConditions,
                },
                compile=False,
            )

        self.derivative_registry = {
            "sine": self._sine_derivative,
            "sin": self._sine_derivative,
            "power": self._power_derivative,
            "exp": self._exponential_derivative,
            "exponential": self._exponential_derivative,
            "cos": self._cosine_derivative,
            "cosine": self._cosine_derivative,
            "sinh": self._sinh_derivative
        }


    # --------------------------------------------------------
    # 2. Power PINN inference
    # --------------------------------------------------------

    def _power_derivative(
        self,
        variable_value,
        coefficient,
        parameter
    ):
        """
        Evaluate derivative of:

            coefficient * x^parameter

        using the trained Power PINN.
        """

        x = tf.constant(
            [[float(variable_value)]],
            dtype=self.DTYPE
        )

        power = tf.constant(
            [[float(parameter)]],
            dtype=self.DTYPE
        )

        coefficient = tf.constant(
            [[float(coefficient)]],
            dtype=self.DTYPE
        )

        with tf.GradientTape() as tape:

            tape.watch(x)

            model_input = tf.concat(
                [
                    x,
                    power,
                    coefficient
                ],
                axis=1
            )

            prediction = self.power_model(
                model_input,
                training=False
            )

        derivative = tape.gradient(
            prediction,
            x
        )

        return float(
            derivative.numpy()[0, 0]
        )

    # --------------------------------------------------------
    #  Exponential inference
    # --------------------------------------------------------
    def _exponential_derivative(
          self,
          variable_value,
          coefficient,
          parameter,
      ):
          """Differentiate coefficient * exp(parameter * x)."""
          x = tf.constant(
              [[float(variable_value)]], dtype=self.DTYPE
          )
          rate = tf.constant(
              [[float(parameter)]], dtype=self.DTYPE
          )
          amplitude = tf.constant(
              [[float(coefficient)]], dtype=self.DTYPE
          )

          with tf.GradientTape() as tape:
              tape.watch(x)

              # Exponential model input order: [x, rate, coefficient]
              prediction = self.exponential_model(
                  tf.concat([x, rate, amplitude], axis=1),
                  training=False,
              )

          derivative = tape.gradient(prediction, x)

          if derivative is None:
              raise RuntimeError(
                  "Exponential model derivative is unavailable."
              )

          return float(derivative.numpy()[0, 0])


    # --------------------------------------------------------
    # 3. Sine PINN inference
    # --------------------------------------------------------

    def _sine_derivative(
        self,
        variable_value,
        coefficient,
        parameter
    ):
        """
        Evaluate derivative of:

            coefficient * sin(parameter * x)

        using the trained Sine PINN.

        Here:
            coefficient = amplitude
            parameter   = frequency
        """

        x = tf.constant(
            [[float(variable_value)]],
            dtype=self.DTYPE
        )

        amplitude = tf.constant(
            [[float(coefficient)]],
            dtype=self.DTYPE
        )

        frequency = tf.constant(
            [[float(parameter)]],
            dtype=self.DTYPE
        )

        with tf.GradientTape() as tape:

            tape.watch(x)

            model_input = tf.concat(
                [
                    x,
                    amplitude,
                    frequency
                ],
                axis=1
            )

            prediction = self.sine_model(
                model_input,
                training=False
            )

        derivative = tape.gradient(
            prediction,
            x
        )

        return float(
            derivative.numpy()[0, 0]
        )
    
    def _cosine_derivative(
        self,
        variable_value,
        coefficient,
        parameter
    ):
        """
        Evaluate derivative of:

            coefficient * sin(parameter * x)

        using the trained Sine PINN.

        Here:
            coefficient = amplitude
            parameter   = frequency
        """

        x = tf.constant(
            [[float(variable_value)]],
            dtype=self.DTYPE
        )

        amplitude = tf.constant(
            [[float(coefficient)]],
            dtype=self.DTYPE
        )

        frequency = tf.constant(
            [[float(parameter)]],
            dtype=self.DTYPE
        )

        with tf.GradientTape() as tape:

            tape.watch(x)

            model_input = tf.concat(
                [
                    x,
                    amplitude,
                    frequency
                ],
                axis=1
            )

            prediction = self.cosine_model(
                model_input,
                training=False
            )

        derivative = tape.gradient(
            prediction,
            x
        )

        return float(
            derivative.numpy()[0, 0]
        )


    # --------------------------------------------------------
    # Sinh PINN inference
    # --------------------------------------------------------

    def _sinh_derivative(
        self,
        variable_value,
        coefficient,
        parameter
    ):
        """Differentiate coefficient * sinh(parameter * x) using the PINN.

        The saved model predicts sinh(a*x) from [x, a]. The leading
        coefficient is an external amplitude. Autodiff already includes
        the chain-rule factor from a; do not multiply by a a second time.
        """
        if self.sinh_model is None:
            raise ValueError(
                "Provide sinh_model_path when constructing JacobianPINNEngine."
            )

        x = tf.constant([[float(variable_value)]], dtype=self.DTYPE)
        rate = tf.constant([[float(parameter)]], dtype=self.DTYPE)
        amplitude = tf.constant([[float(coefficient)]], dtype=self.DTYPE)

        with tf.GradientTape() as tape:
            tape.watch(x)
            prediction = amplitude * self.sinh_model(
                tf.concat([x, rate], axis=1),
                training=False,
            )

        derivative = tape.gradient(prediction, x)
        if derivative is None:
            raise RuntimeError("Sinh model derivative is unavailable.")

        return float(derivative.numpy()[0, 0])


    # --------------------------------------------------------
    # 4. Route one term to the appropriate PINN
    # --------------------------------------------------------

    def _route_derivative(
        self,
        term,
        variable_value
    ):

        function_type = (
            term["function"]
            .strip()
            .lower()
        )

        coefficient = float(
            term["coefficient"]
        )

        parameter = float(
            term["parameter"]
        )

        # ----------------------------------------------------
        # Make sure the requested function family exists
        # ----------------------------------------------------

        if function_type not in self.derivative_registry:

            raise ValueError(
                f"Unsupported function type: "
                f"{function_type}"
            )

        # ----------------------------------------------------
        # Look up the appropriate derivative function
        # ----------------------------------------------------

        derivative_function = (
            self.derivative_registry[
                function_type
            ]
        )

        return derivative_function(
            variable_value=variable_value,
            coefficient=coefficient,
            parameter=parameter
        )


    # --------------------------------------------------------
    # 5. Calculate one partial derivative
    # --------------------------------------------------------

    def _calculate_partial(
        self,
        equation,
        target_variable,
        variable_values
    ):

        target_variable = (
            target_variable
            .strip()
            .lower()
        )

        derivative_total = 0.0

        for term in equation["terms"]:

            term_variable = (
                term["variable"]
                .strip()
                .lower()
            )

            # ------------------------------------------------
            # Term does not depend on requested variable
            # ------------------------------------------------

            if term_variable != target_variable:
                continue

            # ------------------------------------------------
            # Get value of x, y, z, etc.
            # ------------------------------------------------

            variable_value = (
                variable_values[
                    target_variable
                ]
            )

            # ------------------------------------------------
            # Route this term to the correct PINN
            # ------------------------------------------------

            term_derivative = (
                self._route_derivative(
                    term=term,
                    variable_value=variable_value
                )
            )

            derivative_total += (
                term_derivative
            )

        return derivative_total


    # --------------------------------------------------------
    # 6. Public Jacobian method
    # --------------------------------------------------------

    def jacobian(
        self,
        system,
        variable_values,
        variables=None
    ):
        """
        Construct the Jacobian matrix.

        Example:

            F(x,y) = [f1(x,y), f2(x,y)]

                  | df1/dx   df1/dy |
            J  =  |                 |
                  | df2/dx   df2/dy |
        """

        # ----------------------------------------------------
        # If variables are not explicitly supplied,
        # use the keys from variable_values.
        # ----------------------------------------------------

        if variables is None:

            variables = tuple(
                variable_values.keys()
            )

        jacobian_rows = []

        # ----------------------------------------------------
        # Each equation becomes one row
        # ----------------------------------------------------

        for equation in system:

            row = []

            # ------------------------------------------------
            # Each independent variable becomes one column
            # ------------------------------------------------

            for variable in variables:

                partial = (
                    self._calculate_partial(
                        equation=equation,
                        target_variable=variable,
                        variable_values=variable_values
                    )
                )

                row.append(
                    partial
                )

            jacobian_rows.append(
                row
            )

        return np.array(
            jacobian_rows,
            dtype=np.float64
        )


    # --------------------------------------------------------
    # 7. Optional method for registering future models
    # --------------------------------------------------------

    def register_function_family(
        self,
        name,
        derivative_function
    ):
        """
        Add another supported function family.

        Example:

            engine.register_function_family(
                "cosine",
                cosine_derivative_function
            )
        """

        name = (
            name
            .strip()
            .lower()
        )

        self.derivative_registry[
            name
        ] = derivative_function
    # ------------------------------------------------------------
    #  8.  Public Help Function
    # ------------------------------------------------------------
    def help(self):
      """
      Display usage information for the Jacobian PINN engine.
      """

      help_text = """
      ============================================================
      JacobianPINNEngine Help
      ============================================================

      PURPOSE
      -------
      Build Jacobian matrices from mixed mathematical function
      families using trained PINN models.

      Currently supported function types:
          - power
          - sine
          - sinh


      BASIC SETUP
      -----------
      Create the engine:

          engine = JacobianPINNEngine(
              sine_model_path="sine_model.keras",
              power_model_path="power_model.keras"
          )


      To add sinh, also pass:
          sinh_model_path="sinh_valley_pinn_log_scaled.keras"

      Legacy models saved with "Valley>Valley" use the included LegacyValley
      class with multiplier 5. Sinh uses Valley with multiplier 10.
      For another legacy activation formula, provide the
      original training class:
          custom_objects={"Valley": OriginalValley}

      SYSTEM FORMAT
      -------------
      Each equation is represented as a dictionary containing
      a list of terms.

      Example:

          system = [
              {
                  "name": "f1",
                  "terms": [
                      {
                          "variable": "x",
                          "function": "power",
                          "coefficient": 2.0,
                          "parameter": 3.0
                      },
                      {
                          "variable": "y",
                          "function": "sine",
                          "coefficient": 4.0,
                          "parameter": 2.0
                      }
                  ]
              }
          ]

      This represents:

          f1(x,y) = 2x^3 + 4sin(2y)


      TERM FORMAT
      -----------
      Log-scaled exponential checkpoints return decoded physical u.
      Use exponential_model_path="exponential_valley_pinn_log_scaled.keras".
      The engine differentiates u directly; no manual rescaling is needed.

      Each term requires:

          variable
              Independent variable used by the term.

          function
              Function family.

              Supported values:
                  "power"
                  "sine" or "sin"
                  "cosine" or "cos"
                  "exp" or "exponential"
                  "sinh"

          coefficient
              Leading coefficient or amplitude.

          parameter
              Meaning depends on function family.

              power:
                  coefficient * x^parameter

              sine:
                  coefficient * sin(parameter * x)

              sinh:
                  coefficient * sinh(parameter * x)


      EVALUATION POINT
      ----------------
      Provide variable values as a dictionary:

          point = {
              "x": 1.0,
              "y": 2.0
          }
      
      DOMAINS
      ----------------
      Each function is defined on slightly different domains.
      Trig functions (sine/cosine) are defined from -π to π with amplitudes from 0.5 to 3.0
      Trig functions have a minimum and maximum amplitude of -5.0 to 5.0
      The Power and Exponential functions are supported over the interval (0,1)
      The Exponential function supports exponential growth rates of 1 to 4, and coefficients of 0.01 to 2.0
      The Power function supports powers of 1 to 5.0, and coefficients of -5.0 to 5.0

      The Sinh model uses x in [0, 1.5] and a in [0.01, 3.01].

      BUILDING THE JACOBIAN
      ---------------------
      Call:

          J = engine.jacobian(
              system=system,
              variable_values=point
          )

      Then:

          print(J)


      EXAMPLE
      -------
      For:

          f1(x,y) = 2x^3 + 4sin(2y)
          f2(x,y) = 3sin(x) + y^4

      use:

          system = [
              {
                  "name": "f1",
                  "terms": [
                      {
                          "variable": "x",
                          "function": "power",
                          "coefficient": 2.0,
                          "parameter": 3.0
                      },
                      {
                          "variable": "y",
                          "function": "sine",
                          "coefficient": 4.0,
                          "parameter": 2.0
                      }
                  ]
              },

              {
                  "name": "f2",
                  "terms": [
                      {
                          "variable": "x",
                          "function": "sine",
                          "coefficient": 3.0,
                          "parameter": 1.0
                      },
                      {
                          "variable": "y",
                          "function": "power",
                          "coefficient": 1.0,
                          "parameter": 4.0
                      }
                  ]
              }
          ]

          point = {
              "x": 1.0,
              "y": 2.0
          }

          J = engine.jacobian(
              system,
              point
          )

          print(J)


      JACOBIAN STRUCTURE
      ------------------
      For:

          F(x,y) = [f1(x,y), f2(x,y)]

      the output is:

              | df1/dx   df1/dy |
          J = |                 |
              | df2/dx   df2/dy |


      ADDING FUNCTION FAMILIES
      ------------------------
      Additional derivative handlers can be registered using:

          engine.register_function_family(
              "cosine",
              cosine_derivative_function
          )


      MODEL LIMITATIONS
      -----------------
      The numerical accuracy and supported input domain depend on
      the training ranges of the underlying PINN models.

      Inputs outside those ranges may produce extrapolation error.

      ============================================================
      """

      print(help_text)
