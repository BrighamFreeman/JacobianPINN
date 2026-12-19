# Import the Jacobian engine from engine.py into a different file
#from engine import JacobianPINNEngine

engine = JacobianPINNEngine(
    sine_model_path="/content/valley_sine_final.keras",
    power_model_path="/content/power_rule_valley_pinn (2).keras",
    exponential_model_path="/content/exponential_valley_pinn_log_scaled (1).keras",
    sinh_model_path = "/content/sinh_valley_pinn_log_scaled (1).keras",
    cosine_model_path = "/content/cosine_valley_normalized (1).keras"
)

system = [

    {
        "name": "f1",

        "terms": [

            {
                "variable": "x",
                "function": "sinh",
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
                "function": "exp",
                "coefficient": 1.0,
                "parameter": 2.0
            }
        ]
    }
]

point = {
    "x": 1.0,
    "y": 0.5
}

J = engine.jacobian(
    system=system,
    variable_values=point
)

print(J)
