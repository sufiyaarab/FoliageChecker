"""FoliageChecker demo UI: a small local web page on top of predict.py.

    python app.py                      # then open http://localhost:8000
    python app.py --model_dir experiments/joint_mobilenetv3 --ood_dataset plantvillage

Uses only the Python standard library for the server (no Flask/Gradio), so nothing
extra to install and it runs offline. The page (demo_ui/index.html) sends the photos
as base64 JSON to /predict; this script runs predict.predict_images() (same model,
OOD threshold and multi-photo averaging as the command line) and a Grad-CAM for the
top class on the first accepted photo, and sends the result back as JSON.
"""
import argparse
import base64
import io
import json
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

from PIL import Image

import utils
from gradcam import GradCAM, overlay
from model.data_loader import make_transform
from predict import load_model, load_temperature, load_threshold, predict_images

UI_DIR = Path(__file__).parent / 'demo_ui'
STATIC = {'/': ('index.html', 'text/html; charset=utf-8'),
          '/vine.png': ('vine.png', 'image/png')}


def to_data_url(array_or_image):
    image = array_or_image if isinstance(array_or_image, Image.Image) else Image.fromarray(array_or_image)
    buffer = io.BytesIO()
    image.save(buffer, format='PNG')
    return 'data:image/png;base64,' + base64.b64encode(buffer.getvalue()).decode()


class Demo:
    def __init__(self, args):
        self.device = str(utils.get_device(args.device))
        self.model, self.params = load_model(args.model_dir, 'best', self.device)
        self.threshold = None if args.no_ood else load_threshold(args.model_dir, args.ood_dataset)
        self.temperature = 1.0 if args.no_calibration else load_temperature(args.model_dir, args.ood_dataset)
        print(f'Model {args.model_dir}, OOD threshold {self.threshold}, '
              f'temperature {self.temperature:.2f} ({args.ood_dataset})')

    def run(self, photos):
        images = [Image.open(io.BytesIO(base64.b64decode(p.split(',', 1)[-1]))).convert('RGB')
                  for p in photos[:3]]
        result = predict_images(self.model, self.params, images, self.threshold,
                                device=self.device, temperature=self.temperature)
        if not result['rejected']:
            first = next(i for i, p in enumerate(result['photos']) if p['accepted'])
            size = self.params.image_size
            tensor = make_transform(self.params)(images[first]).unsqueeze(0).to(self.device)
            cam_tool = GradCAM(self.model)
            cam, _ = cam_tool(tensor, class_idx=result['prediction']['class_id'])
            cam_tool.remove()
            shown = images[first].resize((size, size))
            result['photo_url'] = to_data_url(shown)
            result['gradcam_url'] = to_data_url(overlay(shown, cam[0]))
        return result


def make_handler(demo):
    class Handler(BaseHTTPRequestHandler):
        def _send(self, body, content_type, status=200):
            self.send_response(status)
            self.send_header('Content-Type', content_type)
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path not in STATIC:
                return self._send(b'not found', 'text/plain', 404)
            name, content_type = STATIC[self.path]
            self._send((UI_DIR / name).read_bytes(), content_type)

        def do_POST(self):
            if self.path != '/predict':
                return self._send(b'not found', 'text/plain', 404)
            try:
                body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
                result = demo.run(body['photos'])
                status = 200
            except Exception as error:  # show the error on the page instead of crashing
                result, status = {'error': str(error)}, 400
            self._send(json.dumps(result).encode(), 'application/json', status)

        def log_message(self, fmt, *args):
            pass  # keep the terminal quiet during the demo

    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--model_dir', default='experiments/joint_mobilenetv3')
    parser.add_argument('--ood_dataset', default='fieldplant', choices=['fieldplant', 'plantvillage'])
    parser.add_argument('--no_ood', action='store_true')
    parser.add_argument('--no_calibration', action='store_true', help='show raw confidences')
    parser.add_argument('--port', type=int, default=8000)
    parser.add_argument('--device', default='auto')
    args = parser.parse_args()
    demo = Demo(args)
    server = HTTPServer(('127.0.0.1', args.port), make_handler(demo))
    print(f'FoliageChecker running at http://localhost:{args.port}  (Ctrl+C to stop)')
    server.serve_forever()


if __name__ == '__main__':
    main()
