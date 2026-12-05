"""Use the project's verified RapidOCR models in the common drawing OCR pipeline."""
import cv2
from rapidocr import LangRec, ModelType, OCRVersion, RapidOCR

from service.models import rapidocr_params
from .cli import recognize_file


class RapidPredictor:
    def __init__(self):
        params = rapidocr_params()
        params.update({
            "Rec.lang_type": LangRec.ESLAV,
            "Det.ocr_version": OCRVersion.PPOCRV5, "Rec.ocr_version": OCRVersion.PPOCRV5,
            "Det.model_type": ModelType.MOBILE, "Rec.model_type": ModelType.MOBILE,
            "Det.limit_side_len": 4096, "Global.max_side_len": 4096,
            "EngineConfig.onnxruntime.intra_op_num_threads": 2,
            "EngineConfig.onnxruntime.inter_op_num_threads": 1,
        })
        self.engine = RapidOCR(params=params)

    def predict(self, rgb):
        result = self.engine(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), use_det=True, use_cls=False, use_rec=True)
        return [{"rec_texts": result.txts if result.txts is not None else [],
                 "rec_scores": result.scores if result.scores is not None else [],
                 "rec_polys": result.boxes if result.boxes is not None else []}]


def run_ocr(image):
    return recognize_file(image, engine=RapidPredictor(), engine_name="rapidocr")
