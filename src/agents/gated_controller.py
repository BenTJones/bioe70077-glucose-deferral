from src.agents.ensemble import EnsembleController
from src.agents.reference_controller import ReferenceController
class GatedController(EnsembleController):
    def __init__(self, ensemble, gate):
        super().__init__(ensemble)

        self.gate = gate
        self.reference = ReferenceController()

        self.last_decision = None
        self.last_learned_action = None
        self.last_reference_action = None

    def reset(self):
        super().reset()

        self.gate.reset()
        self.reference.reset()

        self.last_decision = None
        self.last_learned_action = None
        self.last_reference_action = None

    def predict(self, observation, env):
        learned_action = super().predict(
            observation,
            env,
        )

        prediction = self.last_prediction

        decision = self.gate.decide(
            observation,
            prediction,
        )

        reference_action = (
            self.reference.predict_from_step(
                env.last_step
            )
        )

        self.last_decision = decision
        self.last_learned_action = learned_action
        self.last_reference_action = reference_action

        if decision.deferred:
            return reference_action

        return learned_action