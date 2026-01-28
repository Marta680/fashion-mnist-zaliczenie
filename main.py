import os
import numpy as np
from flask import Flask, render_template, request
from werkzeug.utils import secure_filename
from tensorflow.keras.models import load_model
from PIL import Image

app = Flask(__name__)
app.config["SECRET_KEY"] = "moj_sekretny_klucz"
app.config["UPLOAD_FOLDER"] = "static/uploads"


os.makedirs(app.config["UPLOAD_FOLDER"], exist_ok=True)  


class_names = ['T-shirt/top', 'Spodnie', 'Sweter', 'Sukienka', 'Płaszcz', 
               'Sandał', 'Koszula', 'Tenisówka', 'Torebka', 'Botek']

try:
    model_simple = load_model("model_prosty.keras")
except Exception as e:
    print(f"BŁĄD Model Prosty: {e}") 
    model_simple = None


try:
    model_advanced = load_model("model_zaawansowany.keras")
except Exception as e:
    print(f"BŁĄD Model Zaawansowany: {e}")
    model_advanced = None


def prepare_image(path):
    img = Image.open(path).convert('L') 
    img = img.resize((28, 28))
    img_array = np.array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)
    img_array = np.expand_dims(img_array, axis=-1)
    
    return img_array

@app.route("/", methods=["GET", "POST"])
def main_page():
    res1 = "---"
    res2 = "---"
    image_url = None

    if request.method == "POST":
        file = request.files.get('file')
        if file and file.filename != '':
            filename = secure_filename(file.filename)
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(filepath)
            image_url = filepath

            try:
                
                processed_img = prepare_image(filepath)

                if model_simple:
                    pred1 = model_simple.predict(processed_img)
                    idx1 = np.argmax(pred1)
                    prob1 = np.max(pred1) * 100
                    res1 = f"{class_names[idx1]} ({prob1:.1f}%)"
                else:
                    res1 = "Błąd: Nie załadowano modelu."

                if model_advanced:
                    pred2 = model_advanced.predict(processed_img)
                    idx2 = np.argmax(pred2)
                    prob2 = np.max(pred2) * 100
                    res2 = f"{class_names[idx2]} ({prob2:.1f}%)"
                else:
                    res2 = "Błąd: Nie załadowano modelu."

            except Exception as e:
                res1 = f"Wystąpił błąd: {e}"
                print(e)

    return render_template("index.html", res1=res1, res2=res2, image=image_url)

if __name__ == "__main__":
    app.run(debug=True, port=5001)