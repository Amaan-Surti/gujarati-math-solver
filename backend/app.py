from flask import Flask, request, jsonify
from flask_cors import CORS
from pipeline.preprocess import preprocess_image
from pipeline.segment import segment_equation
from pipeline.classify import classify_characters
from pipeline.assemble import assemble_equation, get_gujarati_equation
from pipeline.solve import solve_equation
import traceback
import cv2
import base64

app = Flask(__name__)
CORS(app)

@app.route('/predict', methods=['POST'])
def predict():
    if 'image' not in request.files:
        return jsonify({'error': 'No image provided'}), 400
        
    model_name = request.form.get('model_name', 'model_05_aug_residual_cnn')
    file = request.files['image']
    img_data = file.read()
    
    try:
        # Two-pass preprocessing: coarse binary + grayscale
        bin_img, gray_img = preprocess_image(img_data)
        
        # Segmentation uses coarse binary for detection,
        # then re-binarizes each character from grayscale
        chars = segment_equation(bin_img, gray_img=gray_img)
        if not chars:
            return jsonify({'error': 'No characters detected in the image.'}), 400
            
        predictions = classify_characters(chars, model_name=model_name)
        math_expr = assemble_equation(predictions)
        guj_expr = get_gujarati_equation(predictions)
        result = solve_equation(math_expr)
        
        annotated = cv2.cvtColor(bin_img, cv2.COLOR_GRAY2BGR)
        for p in predictions:
            x, y, w, h = p['x'], p['y'], p['w'], p['h']
            cv2.rectangle(annotated, (x, y), (x+w, y+h), (0, 255, 0), 2)
            text = f"{p['label']} {p['confidence']:.2f}"
            cv2.putText(annotated, text, (x, max(15, y - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
            
        _, buffer = cv2.imencode('.jpg', annotated)
        annotated_b64 = "data:image/jpeg;base64," + base64.b64encode(buffer).decode('utf-8')
        
        return jsonify({
            'gujarati_equation': guj_expr,
            'math_expression': math_expr,
            'result': result,
            'annotated_image': annotated_b64,
            'predictions': [{'label': p['label'], 'confidence': round(p['confidence'], 4)} for p in predictions]
        })
        
    except Exception as e:
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)
