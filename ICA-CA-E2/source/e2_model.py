import copy
import torch
from torch import nn

from ultralytics.cfg import get_cfg
from ultralytics.nn.tasks import DetectionModel

from e2_fusion import (
    TransformerFusionBlock,
    E1P5Fusion
)


class ICACAE2(DetectionModel):

    def __init__(self, rca=True):
        super().__init__(
            cfg="yolo11l.yaml",
            ch=3,
            nc=1,
            verbose=False
        )

        self.args = get_cfg()

        self.thermal_backbone = copy.deepcopy(
            nn.Sequential(*list(self.model)[:11])
        )

        self.fusions = nn.ModuleDict({
            "4": TransformerFusionBlock(
                512, 20, 20
            ),
            "6": TransformerFusionBlock(
                512, 16, 16
            ),
            "10": (
                E1P5Fusion(512, 10, 10)
                if rca else
                TransformerFusionBlock(
                    512, 10, 10
                )
            )
        })

    def _predict_once(
        self, x, profile=False, embed=None
    ):
        # Allow native YOLO11 initialization.
        if not hasattr(self, "fusions"):
            return super()._predict_once(
                x, profile, embed
            )

        if x.ndim != 4 or x.shape[1] != 6:
            raise ValueError(
                "Expected aligned RGB+thermal Bx6xHxW"
            )

        rgb = x[:, :3]
        thermal = x[:, 3:]

        features = []

        for i in range(11):
            rgb = self.model[i](rgb)
            thermal = self.thermal_backbone[i](
                thermal
            )

            if str(i) in self.fusions:
                fused = self.fusions[str(i)](
                    [rgb, thermal]
                )
                features.append(fused)
            else:
                features.append(rgb)

        x = features[10]

        for m in list(self.model)[11:]:
            if isinstance(m.f, int):
                inp = (
                    x if m.f == -1
                    else features[m.f]
                )
            else:
                inp = [
                    x if j == -1 else features[j]
                    for j in m.f
                ]

            x = m(inp)
            features.append(x)

        return x
