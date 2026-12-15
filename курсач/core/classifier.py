from config import BiomechanicsThresholds as BT


class PoseClassifier:
    def classify(
        self,
        l_elbow,
        r_elbow,
        l_shoulder,
        r_shoulder,
        l_knee,
        r_knee,
        spine_tilt,
        l_wrist,
        r_wrist,
        nose,
        mid_shoulder,
    ):
        # обе руки выше головы
        if l_wrist[1] < nose[1] and r_wrist[1] < nose[1]:
            return "Руки подняты вверх"

        if l_wrist[1] < nose[1] or r_wrist[1] < nose[1]:
            return "Поднята одна рука"

        # Т-поза
        if (
            BT.T_POSE_SHOULDER_MIN <= l_shoulder <= BT.T_POSE_SHOULDER_MAX
            and BT.T_POSE_SHOULDER_MIN <= r_shoulder <= BT.T_POSE_SHOULDER_MAX
            and l_elbow > BT.STRAIGHT_ARM_MIN
            and r_elbow > BT.STRAIGHT_ARM_MIN
        ):
            return "Т-поза (руки в стороны)"

        # руки согнуты у лица
        if (
            l_elbow < BT.GUARD_ELBOW_MAX
            and r_elbow < BT.GUARD_ELBOW_MAX
            and l_wrist[1] < mid_shoulder[1]
            and r_wrist[1] < mid_shoulder[1]
        ):
            return "Руки у лица (Защита)"

        avg_knee = (l_knee + r_knee) / 2.0
        if avg_knee < BT.DEEP_SQUAT_ANGLE:
            return "Глубокий присед"
        if BT.DEEP_SQUAT_ANGLE <= avg_knee < BT.HALF_SQUAT_ANGLE:
            return "Полуприсед / Сидит"

        if spine_tilt > BT.SPINE_TILT_MAX:
            return "Наклон корпуса"

        if (
            l_shoulder < BT.RELAXED_SHOULDER_MAX
            and r_shoulder < BT.RELAXED_SHOULDER_MAX
            and avg_knee >= BT.STRAIGHT_ARM_MIN
        ):
            return "Стоит ровно"

        return "Произвольная поза"