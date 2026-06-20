import abc
import time

class OcrEngineInterface(abc.ABC):
    """
    Abstract interface for OCR processing engines.
    Ensures that any new OCR backend conforms to a standard interface.
    """
    
    @abc.abstractmethod
    def process_image(self, image_bytes: bytes) -> tuple[list, float]:
        """
        Process image bytes and return structured OCR details.
        
        Returns:
            tuple: (list of elements, inference_duration_seconds)
            where elements is a list of:
            {
                "box": [[x0,y0], [x1,y1], [x2,y2], [x3,y3]],
                "text": "recognized string",
                "confidence": 0.95
            }
        """
        pass


class RapidOcrService(OcrEngineInterface):
    """
    RapidOCR implementation utilizing ONNX Runtime for CPU processing.
    Loads dependencies lazily on request to avoid slow application startup times.
    """
    
    def __init__(self):
        self._engine = None

    def _get_engine(self):
        """Lazy loader utility for the underlying RapidOCR engine."""
        if self._engine is None:
            try:
                from rapidocr_onnxruntime import RapidOCR
                self._engine = RapidOCR()
            except ImportError:
                raise RuntimeError(
                    "rapidocr-onnxruntime package not installed. Check requirements.txt"
                )
            except Exception as e:
                raise RuntimeError(f"Failed to initialize RapidOCR engine: {str(e)}")
        return self._engine

    def process_image(self, image_bytes: bytes) -> tuple[list, float]:
        """
        Runs RapidOCR ONNX inference against raw image bytes.
        """
        engine = self._get_engine()
        
        start_time = time.time()
        try:
            # Run inference
            result, elapse = engine(image_bytes)
        except Exception as e:
            raise RuntimeError(f"OCR inference execution failed: {str(e)}")
            
        elapsed_seconds = time.time() - start_time
        
        # Structure the results consistently
        detected_elements = []
        if result:
            for item in result:
                box = item[0]
                text = item[1]
                confidence = float(item[2])
                
                detected_elements.append({
                    "box": box,
                    "text": text,
                    "confidence": confidence
                })
                
        return detected_elements, elapsed_seconds
