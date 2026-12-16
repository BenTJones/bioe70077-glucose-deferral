from src.envs.simglucose_env import GlucoseControlEnv
class DevelopmentEvaluationEnv(GlucoseControlEnv):
    def __init__(self, config, *, patient_name):
        config = dict(config)

        if config["partition"] != "validation":
            raise ValueError(
                "Development evaluation requires "
                "the validation scenario partition"
            )

        if config.get("training_patient") is not None:
            raise ValueError(
                "Remove training-patient configuration "
                "before development evaluation"
            )

        super().__init__(config)

        if patient_name not in self.patients:
            raise ValueError(
                "Development evaluation patient must "
                "belong to the training partition"
            )

        self.patients = (patient_name,)

    @staticmethod
    def _partition_patients(manifest, partition):
        if partition != "validation":
            raise ValueError(
                "Only validation scenarios are permitted"
            )

        train = tuple(manifest["train"])
        validation = set(manifest["validation"])

        test = {
            patient
            for cohort in manifest["test"].values()
            for patient in cohort
        }

        if not train or len(train) != len(set(train)):
            raise ValueError(
                "Invalid training-patient partition"
            )

        if set(train) & (validation | test):
            raise ValueError(
                "Overlapping patient partitions"
            )

        return train

    def reset(self, *, seed=None, options=None):
        if (
            options is None
            or options.get("patient_name") is None
            or options.get("episode_seed") is None
        ):
            raise ValueError(
                "Explicit development patient and "
                "validation scenario required"
            )

        return super().reset(
            seed=seed,
            options=options,
        )

    def step(self, action):
        raise RuntimeError(
            "Development evaluation supports "
            "native evaluation only"
        )