from simglucose.controller.basal_bolus_ctrller import BBController
class ReferenceController:
    def __init__(self):
        self._controller = BBController()

    def reset(self):
        self._controller.reset()

    def predict(
        self,
        observation,
        reward,
        done,
        *,
        patient_name,
        sample_time,
        meal
    ):
        return self._controller.policy(
            observation,
            reward,
            done,
            patient_name=patient_name,
            sample_time=sample_time,
            meal=meal
        )

    def predict_from_step(self, step):
        return self.predict(
            step.observation,
            step.reward,
            step.done,
            patient_name=step.info["patient_name"],
            sample_time=step.info["sample_time"],
            meal=step.info["meal"]
        )