Fix the two failing tests in `tests/test_self_mod.py`.

1. In the `actuator` fixture, pass the *same* `rollback` instance to `ProposalGate` and `SelfModActuator` so that safe points created by the gate are visible on `actuator.rollback_engine.safe_points`.

2. In `test_learn_from_success_updates_model`, change the `target_module` to a simple name without dots (e.g., `"core_db"`) and update assertions to match the stem of `target_path` (which will be `"core_db"`).

Do not change any other tests or files.
