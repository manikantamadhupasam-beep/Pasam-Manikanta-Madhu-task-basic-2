"""Classify an image with a locally trained model."""
import argparse,json
import keras
from pipeline import predict_image
if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--model',default='outputs/real/cats_dogs.keras'); p.add_argument('--image',required=True); a=p.parse_args()
    try:
        model=keras.models.load_model(a.model,compile=False)
        print(json.dumps(predict_image(model,a.image),indent=2))
    except (OSError,ValueError) as exc: p.exit(2,f'Prediction failed: {exc}\n')
