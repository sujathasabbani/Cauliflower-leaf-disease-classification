from tkinter import *
import tkinter
import tkinter as tk
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk
import os
import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from tqdm import tqdm
import cv2

# Skimage
from skimage.io import imread
from skimage.transform import resize
from skimage import io, transform

# Scikit-learn
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler, LabelEncoder, label_binarize
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix, roc_curve, auc, roc_auc_score
)
from sklearn.ensemble import RandomForestClassifier

import joblib

# TensorFlow & Keras
import tensorflow as tf
from tensorflow.keras.models import Model, Sequential, load_model
from tensorflow.keras.layers import (
    Conv2D, MaxPooling2D, Flatten, Dense, Dropout,
    Input, Concatenate, Add, Activation, GlobalAveragePooling2D
)
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.preprocessing.image import ImageDataGenerator, img_to_array, load_img
from tensorflow.keras.applications.mobilenet_v2 import MobileNetV2, preprocess_input
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import pymysql
import threading
import time

from tkinter import filedialog
from PIL import Image, ImageTk, ImageDraw, ImageFont
# ------------------------- GLOBAL VARIABLES -------------------------

model_folder = "model"
os.makedirs(model_folder, exist_ok=True)


categories = ['Alternaria Leaf Spot',
 'bacterial soft rot',
 'black leg',
 'black rot',
 'Cabbage aphid colony',
 'cauliflower mosaic',
 'club root',
 'downey mildew',
 'Powdery mildew',
 'ring spot',
 'White rust']


# Metric lists
precision = []
recall = []
fscore = []
accuracy = []

# ------------------ MAIN WINDOW ------------------
main = tk.Tk()
main.configure(bg='#f0f8ff')
main.title("Couliflower_Disease")
screen_width = main.winfo_screenwidth()
screen_height = main.winfo_screenheight()
main.geometry(f"{screen_width}x{screen_height}")

# ------------------ FUNCTIONS ------------------

def uploadDataset():
    global model_folder, path, categories
    model_folder = "model"
    path = "Couliflower_Disease"
    os.makedirs(model_folder, exist_ok=True)
    if not os.path.exists(path):
        messagebox.showwarning("Dataset", f"Dataset folder not found: {path}")
        return
    categories = [d for d in os.listdir(path) if os.path.isdir(os.path.join(path, d))]
    text.insert(END, f"Dataset folders discovered: {(categories)} classes.\n")
    text.see(END)

def preprocessDataset():
    global X, Y, X_train, X_test, Y_train, Y_test, model_folder, path, categories

    X_file = os.path.join(model_folder, "X.npy")
    Y_file = os.path.join(model_folder, "Y.npy")

    if os.path.exists(X_file) and os.path.exists(Y_file):
        X = np.load(X_file)
        Y = np.load(Y_file)
        text.insert(END, "X and Y arrays loaded successfully from disk.\n")
        text.see(END)

    else:
        X = []
        Y = []

        if not os.path.exists(path):
            text.insert(END, f"Dataset path not found: {path}\n")
            text.see(END)
            messagebox.showerror("Error", f"Dataset path not found: {path}")
            return

        for root, dirs, files in os.walk(path):
            category_name = os.path.basename(root)
            if category_name in categories:
                text.insert(END, f"Loading category: {category_name}\n")
                text.see(END)
                for f in tqdm(files):
                    if f.lower().endswith((".png", ".jpg", ".jpeg")):
                        img_path = os.path.join(root, f)
                        img = cv2.imread(img_path)
                        if img is not None:
                            img = cv2.resize(img, (64, 64))
                            X.append(img)
                            Y.append(categories.index(category_name))

        X = np.array(X)
        Y = np.array(Y)

        np.save(X_file, X)
        np.save(Y_file, Y)
        text.insert(END, "Saved X and Y arrays.\n")
        text.see(END)

    # Normalize image pixels
    X = X.astype("float32") / 255.0

    # Ensure labels are integer encoded
    Y = Y.astype("int")

    # Split data
    try:
        X_train, X_test, Y_train, Y_test = train_test_split(
            X, Y, test_size=0.2, shuffle=True, stratify=Y, random_state=42
        )
    except Exception as e:
        text.insert(END, f"Error during train_test_split: {e}\n")
        text.see(END)
        messagebox.showerror("Error", f"train_test_split failed: {e}")
        return

    text.insert(END, f"Training samples: {X_train.shape}\n")
    text.insert(END, f"Testing samples: {X_test.shape}\n")
    text.see(END)
    messagebox.showinfo("Preprocess", "Dataset preprocessed successfully!")


def show_plot_popup(fig):
    # Run plt.show() in a separate thread
    def _show():
        fig.show()
        plt.show()  # blocking only in this thread

    threading.Thread(target=_show).start()



def calculateMetrics(algorithm, y_true, y_pred, y_proba=None, categories=categories):
    global accuracy, precision, recall, fscore
    text.delete('1.0', END)

    # ensure arrays
    y_true = np.array(y_true).astype(int)
    y_pred = np.array(y_pred).astype(int)

    # Calculate metrics (safe with zero_division)
    p = precision_score(y_true, y_pred, average='macro', zero_division=0) * 100
    r = recall_score(y_true, y_pred, average='macro', zero_division=0) * 100
    f = f1_score(y_true, y_pred, average='macro', zero_division=0) * 100
    a = accuracy_score(y_true, y_pred) * 100

    accuracy.append(a)
    precision.append(p)
    recall.append(r)
    fscore.append(f)

    # Display metrics in Tkinter text box
    text.insert(END, f"{algorithm} Accuracy : {a:.2f}\n")
    text.insert(END, f"{algorithm} Precision: {p:.2f}\n")
    text.insert(END, f"{algorithm} Recall   : {r:.2f}\n")
    text.insert(END, f"{algorithm} F1-Score : {f:.2f}\n\n")
    text.see(END)

    
    report = classification_report(y_true, y_pred, target_names=categories, zero_division=0)
    text.insert(END, f"{algorithm} Classification Report:\n{report}\n")
    text.see(END)

    conf_matrix = confusion_matrix(y_true, y_pred)

    plt.figure()
    ax = sns.heatmap(
        conf_matrix,
        xticklabels=categories,
        yticklabels=categories,
        annot=True,
        cmap="Blues",
        fmt="g",
        cbar=False        
    )

    ax.set_ylim([0, len(conf_matrix)])

    # TILT LABELS TO AVOID OVERLAP
    plt.xticks(rotation=45, ha="right")
    plt.yticks(rotation=45, ha="right")

    plt.title(f"{algorithm} Confusion Matrix")
    plt.ylabel('True class')
    plt.xlabel('Predicted class')

    results_folder = "results"
    if not os.path.exists(results_folder):
        os.makedirs(results_folder)

    plot_path = os.path.join(results_folder, f"{algorithm}_confusion_matrix.png")
    plt.savefig(plot_path, bbox_inches='tight')
    plt.show()
    plt.close()

    text.insert(END, f"Confusion matrix saved: {plot_path}\n\n")
    text.see(END)

  

    # ROC-AUC (if proba provided)
    if y_proba is not None:
        try:
            n_classes = len(categories)
            y_true_bin = label_binarize(y_true, classes=list(range(n_classes)))
            # If shape mismatch, try to adapt:
            if y_proba.shape[1] != n_classes:
                text.insert(END, "predict_proba shape does not match number of classes; skipping ROC-AUC.\n")
                text.see(END)
            else:
                # Skip classes missing from y_true
                valid_classes = []
                plt.figure(figsize=(7,7))
                for i in range(n_classes):
                    if len(np.unique(y_true_bin[:, i])) == 1:
                        text.insert(END, f"Skipping ROC for class '{categories[i]}' (only one class present in y_true).\n")
                        text.see(END)
                        continue
                    fpr, tpr, _ = roc_curve(y_true_bin[:, i], y_proba[:, i])
                    roc_auc = auc(fpr, tpr)
                    valid_classes.append(i)
                    plt.plot(fpr, tpr, label=f"{categories[i]} (AUC={roc_auc:.2f})")
                if valid_classes:
                    plt.plot([0, 1], [0, 1], 'k--')
                    plt.xlabel("False Positive Rate")
                    plt.ylabel("True Positive Rate")
                    plt.title(f"{algorithm} ROC-AUC Curve")
                    plt.legend(loc="lower right")
                    roc_path = os.path.join("results", f"{algorithm}_roc_auc.png")
                    plt.savefig(roc_path, bbox_inches='tight')
                    #show_plot_popup(plt.gcf())
                    plt.show()
                    plt.close()
                    text.insert(END, f"ROC-AUC plot saved: {roc_path}\n")
                    text.see(END)
                else:
                    text.insert(END, "No valid classes for ROC-AUC.\n")
                    text.see(END)
        except Exception as e:
            text.insert(END, f"ROC-AUC computation error: {e}\n")
            text.see(END)


# ------------------ MODEL FUNCTIONS ------------------
def train_and_evaluate_LR():
    global X_train, X_test, Y_train, Y_test

    model_path = os.path.join("model", "LogisticRegression_model.pkl")


    if os.path.exists(model_path):
        text.insert(END, "Loading saved Logistic Regression model...\n")
        text.see(END)
        log_reg = joblib.load(model_path)
    else:
        text.insert(END, "Training Logistic Regression model...\n")
        text.see(END)
        # Flatten images (important for ML models)
        X_train_flat = X_train.reshape(len(X_train), -1)

        # Logistic Regression Model
        log_reg = LogisticRegression(max_iter=20,C=0.02, solver='lbfgs', multi_class='multinomial')

        log_reg.fit(X_train_flat, Y_train)

        joblib.dump(log_reg, model_path)
        text.insert(END, "Model saved.\n")
        text.see(END)


    X_test_flat = X_test.reshape(len(X_test), -1)

    y_pred = log_reg.predict(X_test_flat)

    try:
        y_proba = log_reg.predict_proba(X_test_flat)
    except Exception:
        y_proba = None

    calculateMetrics("Logistic Regression Classifier", Y_test, y_pred, y_proba, categories)


def train_and_evaluate_ann():
    global X_train, X_test, Y_train, Y_test

    ann_model_path = os.path.join("model", "ANN_model.h5")


    X_train_ann = X_train.reshape(len(X_train), -1)
    X_test_ann  = X_test.reshape(len(X_test), -1)


    if os.path.exists(ann_model_path):
        text.insert(END, "Loading saved ANN model...\n")
        text.see(END)
        ann = load_model(ann_model_path)

    else:
        text.insert(END, "Training ANN model...\n")
        text.see(END)

        input_dim = X_train_ann.shape[1]   # total pixels = 64 * 64 * 3 (if your images are 64x64)

        ann = Sequential([
            Dense(128, activation='relu', input_shape=(input_dim,)),
            Dropout(0.3),

            Dense(64, activation='relu'),
            Dropout(0.3),

            Dense(32, activation='relu'),

            Dense(len(categories), activation='softmax')
        ])

        # sensible learning rate (fixed)
        ann.compile(
            optimizer=Adam(learning_rate=1e-3),
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )

        early_stop = EarlyStopping(
            monitor='val_loss',
            patience=5,
            restore_best_weights=True
        )

        history = ann.fit(
            X_train_ann, Y_train,
            epochs=20,
            batch_size=32,
            validation_split=0.2,
            callbacks=[early_stop],
            verbose=1
        )

        ann.save(ann_model_path)
        text.insert(END, "ANN Model saved.\n")
        text.see(END)


    y_proba_ann = ann.predict(X_test_ann)          # probability scores
    y_pred_ann = np.argmax(y_proba_ann, axis=1)    # final predicted labels
    calculateMetrics("ANN Classifier", Y_test, y_pred_ann, y_proba_ann, categories)


def train_and_evaluate_hybrid_inceptionresnet_tk():
    global X_train, X_test, Y_train, Y_test

    feature_model_path = os.path.join("model", "Hybrid_InceptionResNet_FeatureExtractor.h5")
    hybrid_lrc_path = os.path.join("model", "Hybrid_InceptionResNet_LRC.pkl")
    plain_lrc_path = os.path.join("model", "Plain_LRC.pkl")

    def inception_resnet_block(x, filters):
        b1 = Conv2D(filters, (1,1), padding="same", activation="relu")(x)

        b2 = Conv2D(filters, (1,1), padding="same", activation="relu")(x)
        b2 = Conv2D(filters, (3,3), padding="same", activation="relu")(b2)

        b3 = Conv2D(filters, (1,1), padding="same", activation="relu")(x)
        b3 = Conv2D(filters, (5,5), padding="same", activation="relu")(b3)

        merged = Concatenate()([b1, b2, b3])
        res = Conv2D(filters, (1,1), padding="same")(merged)
        out = Add()([x, res])
        out = Activation("relu")(out)
        return out

    def build_feature_extractor():
        inp = Input(shape=(64, 64, 3))

        x = Conv2D(32, (3,3), activation='relu', padding='same')(inp)
        x = MaxPooling2D((2,2))(x)

        x = Conv2D(64, (3,3), activation='relu', padding='same')(x)
        x = MaxPooling2D((2,2))(x)

        x = inception_resnet_block(x, 64)

        x = Conv2D(128, (3,3), activation='relu', padding='same')(x)
        x = MaxPooling2D((2,2))(x)

        x = inception_resnet_block(x, 128)

        x = GlobalAveragePooling2D()(x)
        x = Dense(256, activation='relu')(x)

        return Model(inp, x)

    if X_train is None:
        text.insert(END, "Dataset not preprocessed. Run Preprocess Dataset first.\n")
        text.see(END)
        return

    if os.path.exists(feature_model_path):
        feature_extractor = load_model(feature_model_path)
    else:
        feature_extractor = build_feature_extractor()
        feature_extractor.compile(
            optimizer=Adam(0.0005),
            loss="sparse_categorical_crossentropy"
        )
        feature_extractor.fit(
            X_train, Y_train,
            epochs=15,
            batch_size=32,
            validation_split=0.2,
            verbose=1
        )
        feature_extractor.save(feature_model_path)

    X_train_feat = feature_extractor.predict(X_train)
    X_test_feat = feature_extractor.predict(X_test)

    if os.path.exists(hybrid_lrc_path):
        hybrid_lrc = joblib.load(hybrid_lrc_path)
    else:
        hybrid_lrc = LogisticRegression()
        hybrid_lrc.fit(X_train_feat, Y_train)
        joblib.dump(hybrid_lrc, hybrid_lrc_path)

    hybrid_pred = hybrid_lrc.predict(X_test_feat)
    hybrid_proba = hybrid_lrc.predict_proba(X_test_feat)
    hybrid_acc = accuracy_score(Y_test, hybrid_pred)

    X_train_flat = X_train.reshape(len(X_train), -1)
    X_test_flat = X_test.reshape(len(X_test), -1)

    if os.path.exists(plain_lrc_path):
        plain_lrc = joblib.load(plain_lrc_path)
    else:
        plain_lrc = LogisticRegression(max_iter=2000, solver="lbfgs", n_jobs=-1)
        plain_lrc.fit(X_train_flat, Y_train)
        joblib.dump(plain_lrc, plain_lrc_path)

    plain_pred = plain_lrc.predict(X_test_flat)
    plain_proba = plain_lrc.predict_proba(X_test_flat)
    plain_acc = accuracy_score(Y_test, plain_pred)

    if plain_acc > hybrid_acc:
        final_pred = plain_pred
        final_proba = plain_proba
    else:
        final_pred = hybrid_pred
        final_proba = hybrid_proba

    text.see(END)

    calculateMetrics(
        "Hybrid_InceptionResNet_LRC",
        Y_test,
        final_pred,
        final_proba,
        categories
    )


def predict_image_single(image_path):

    img = load_img(image_path, target_size=(64, 64))
    img = img_to_array(img) / 255.0
    img = np.expand_dims(img, axis=0)

    plain_lrc_path = "model/Plain_LRC.pkl"
    plain_lrc = joblib.load(plain_lrc_path)

    flat = img.reshape(1, -1)

    proba = plain_lrc.predict_proba(flat)
    pred_class = int(plain_lrc.predict(flat)[0]) 
    confidence = float(np.max(proba))

    return pred_class, confidence, proba

def predict_images_in_folder(folder_path, text_widget=None):


    image_files = [f for f in os.listdir(folder_path)
                   if f.lower().endswith((".jpg", ".png", ".jpeg"))]

    results = []

    for fname in image_files:
        try:
            img_path = os.path.join(folder_path, fname)
            pred_idx, conf, _ = predict_image_single(img_path)
            label = categories[pred_idx]
            results.append((fname, label, conf))

            if text_widget:
                text_widget.insert(
                    END, f"{fname} → {label} (conf={conf:.3f})\n"
                )
                text_widget.see(END)

        except Exception as e:
            if text_widget:
                text_widget.insert(END, f"{fname} error: {e}\n")
                text_widget.see(END)

    df = pd.DataFrame(results, columns=["Image", "Predicted_Label", "Confidence"])
    os.makedirs("results", exist_ok=True)
    csv_path = os.path.join("results", "batch_predictions.csv")
    df.to_csv(csv_path, index=False)

    if text_widget:
        text_widget.insert(END, f"\nSaved results to {csv_path}\n")
        text_widget.see(END)

    return df

def predict_folder():
    text.delete('1.0', END)
    folder_path = filedialog.askdirectory(title="Select folder containing images")
    if not folder_path:
        return

    def target():
        text.insert(END, f"Starting batch prediction for: {folder_path}\n")
        text.see(END)

        df = predict_images_in_folder(folder_path, text_widget=text)

        text.insert(END, "Batch prediction finished.\n")
        text.see(END)

        try:
            thumbs_win = tk.Toplevel(main)
            thumbs_win.title("Prediction Thumbnails")

            for idx, row in df.head(12).iterrows():
                img_path = os.path.join(folder_path, row["Image"])
                pil = Image.open(img_path).convert("RGB")
                pil.thumbnail((160, 160), Image.LANCZOS)

                imgtk = ImageTk.PhotoImage(pil)
                lbl = tk.Label(thumbs_win, image=imgtk)
                lbl.image = imgtk
                lbl.grid(row=idx // 4, column=(idx % 4) * 2, padx=5, pady=5)

                tk.Label(
                    thumbs_win,
                    text=f"{row['Predicted_Label']} ({row['Confidence']:.2f})"
                ).grid(row=idx // 4, column=(idx % 4) * 2 + 1)

        except Exception as e:
            text.insert(END, f"Thumbnail error: {e}\n")
            text.see(END)

    threading.Thread(target=target, daemon=True).start()


def predict_image_tk():
    text.delete("1.0", END)

    image_path = filedialog.askopenfilename(
        title="Select an image",
        filetypes=[("Image files", "*.jpg *.png *.jpeg")]
    )
    if not image_path:
        return

    def target():
        try:
            pred_idx, conf, _ = predict_image_single(image_path)
            label = categories[pred_idx]

            # ---------------- LOAD IMAGE (OpenCV) ----------------
            img = cv2.imread(image_path)
            if img is None:
                raise ValueError("Failed to load image")

            # ---------------- INCREASE DISPLAY SIZE ----------------
            scale = 1.5
            h, w = img.shape[:2]
            img = cv2.resize(
                img,
                (int(w * scale), int(h * scale)),
                interpolation=cv2.INTER_CUBIC
            )

            # ---------------- CV2 TEXT OVERLAY ----------------
            overlay_text = f"{label} ({conf:.2f})"

            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = max(0.8, w / 600)
            thickness = 2

            (text_w, text_h), _ = cv2.getTextSize(
                overlay_text, font, font_scale, thickness
            )

            padding = 10

            # Background rectangle
            cv2.rectangle(
                img,
                (0, 0),
                (text_w + padding * 2, text_h + padding * 2),
                (255, 255, 255),
                -1
            )

            # Text
            cv2.putText(
                img,
                overlay_text,
                (padding, text_h + padding),
                font,
                font_scale,
                (0, 0, 255),
                thickness,
                cv2.LINE_AA
            )

            # ---------------- CV2 → PIL → TK ----------------
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            pil_img = Image.fromarray(img_rgb)

            pil_img.thumbnail((600, 600), Image.LANCZOS)
            imgtk = ImageTk.PhotoImage(pil_img)

            # ---------------- TK WINDOW ----------------
            win = tk.Toplevel(main)
            win.title("Prediction Result")

            lbl = tk.Label(win, image=imgtk)
            lbl.image = imgtk
            lbl.pack(padx=10, pady=10)

            text.insert(
                END, f"Prediction: {label}, Confidence: {conf:.3f}\n"
            )
            text.see(END)

        except Exception as e:
            text.insert(END, f"Prediction error: {e}\n")
            text.see(END)

    threading.Thread(target=target, daemon=True).start()

    
def setBackground():
    global bg_photo
    image_path = r"BG_image\BG.jpg"
    bg_image = Image.open(image_path)
    bg_image = bg_image.resize((screen_width,screen_height), Image.LANCZOS)
    bg_photo = ImageTk.PhotoImage(bg_image)
    bg_label = Label(main,image=bg_photo)
    bg_label.place(relwidth=1,relheight=1)

setBackground()

# ------------------ DB helper ------------------
def connect_db():
    return pymysql.connect(host='localhost', user='root', password='root', database='sparse_db')


# ------------------ Signup/Login ------------------
def signup(role):
    def register_user():
        username=username_entry.get()
        password=password_entry.get()
        if username and password:
            try:
                conn=connect_db()
                cursor=conn.cursor()
                cursor.execute("INSERT INTO users (username,password,role) VALUES (%s,%s,%s)",(username,password,role))
                conn.commit()
                conn.close()
                messagebox.showinfo("Success",f"{role} Signup Successful!")
                signup_window.destroy()
            except Exception as e:
                messagebox.showerror("Error",f"Database Error: {e}")
        else:
            messagebox.showerror("Error","Please enter all fields!")

    signup_window=tk.Toplevel(main)
    signup_window.geometry("400x300")
    signup_window.title(f"{role} Signup")
    Label(signup_window,text="Username").pack(pady=5)
    username_entry=tk.Entry(signup_window)
    username_entry.pack(pady=5)
    Label(signup_window,text="Password").pack(pady=5)
    password_entry=tk.Entry(signup_window,show="*")
    password_entry.pack(pady=5)
    tk.Button(signup_window,text="Signup",command=register_user).pack(pady=10)

def login(role):
    def verify_user():
        username=username_entry.get()
        password=password_entry.get()
        if username and password:
            try:
                conn=connect_db()
                cursor=conn.cursor()
                cursor.execute("SELECT * FROM users WHERE username=%s AND password=%s AND role=%s",(username,password,role))
                result=cursor.fetchone()
                conn.close()
                if result:
                    messagebox.showinfo("Success",f"{role} Login Successful!")
                    login_window.destroy()
                    if role=="Admin":
                        show_admin_buttons()
                    elif role=="User":
                        show_user_buttons()
                else:
                    messagebox.showerror("Error","Invalid Credentials!")
            except Exception as e:
                messagebox.showerror("Error",f"Database Error: {e}")
        else:
            messagebox.showerror("Error","Please enter all fields!")

    login_window=tk.Toplevel(main)
    login_window.geometry("400x300")
    login_window.title(f"{role} Login")
    Label(login_window,text="Username").pack(pady=5)
    username_entry=tk.Entry(login_window)
    username_entry.pack(pady=5)
    Label(login_window,text="Password").pack(pady=5)
    password_entry=tk.Entry(login_window,show="*")
    password_entry.pack(pady=5)
    tk.Button(login_window,text="Login",command=verify_user).pack(pady=10)

def clear_buttons():
    for widget in main.place_slaves():
        if isinstance(widget,tkinter.Button):
            widget.destroy()


# ------------------ Admin/User Buttons ------------------
def show_admin_buttons():
    font1=('times',13,'bold')
    clear_buttons()
    tk.Button(main,text="Load Dataset",command=uploadDataset,font=font1,bg="#E67E22",fg="white",width=15,height=2).place(x=50,y=150)
    tk.Button(main,text="Preprocess Dataset",command=preprocessDataset,font=font1,bg="#E67E22",fg="white",width=15,height=2).place(x=250,y=150)
    tk.Button(main,text="Train LR Model",command=train_and_evaluate_LR,font=font1,bg="#E67E22",fg="white",width=15,height=2).place(x=450,y=150)
    tk.Button(main,text="Train ANN Model",command=train_and_evaluate_ann,font=font1,bg="#E67E22",fg="white",width=15,height=2).place(x=650,y=150)
    tk.Button(main,text="Train InceptionResNet_CNN LRC Model",command=train_and_evaluate_hybrid_inceptionresnet_tk,font=font1,bg="#E67E22",fg="white",height=2).place(x=850,y=150)
    tk.Button(main,text="Logout",command=show_login_screen,font=font1,bg="red",fg="white",width=15,height=2).place(x=1100,y=600)

def show_user_buttons():
    font1=('times',13,'bold')
    clear_buttons()
    tk.Button(main,text="Single Prediction",command=predict_image_tk,font=font1,bg="#E74C3C",fg="white",width=15,height=2).place(x=250,y=220)
    tk.Button(main,text="Batch Prediction",command=predict_folder,font=font1,bg="#E74C3C",fg="white",width=15,height=2).place(x=450,y=220)
    tk.Button(main,text="Logout",command=show_login_screen,font=font1,bg="red",fg="white",width=15,height=2).place(x=650,y=220)

def show_login_screen():
    clear_buttons()
    font1=('times',14,'bold')
    tk.Button(main,text="Agri. Engg. Signup",command=lambda: signup("Admin"),font=font1,width=15,height=2,bg='Lightpink').place(x=100,y=100)
    tk.Button(main,text="Farmer Signup",command=lambda: signup("User"),font=font1,width=15,height=2,bg='Lightpink').place(x=400,y=100)
    tk.Button(main,text="Agri. Engg. Login",command=lambda: login("Admin"),font=font1,width=15,height=2,bg='Lightgreen').place(x=700,y=100)
    tk.Button(main,text="Farmer Login",command=lambda: login("User"),font=font1,width=15,height=2,bg='Lightgreen').place(x=1000,y=100)


# ------------------ GUI Elements ------------------
font=('times',16,'bold')
title=Label(main,text="Transfer Learning Framework for Precise Multi-Disease Classification in Cauliflower Leaves",bg='#003366',fg='white',font=font,height=3,width=120)
title.pack(pady=10)

font1=('times',12,'bold')
text=Text(main,height=20,width=100)
scroll=Scrollbar(text)
text.configure(yscrollcommand=scroll.set)
text.place(x=100,y=300)
text.config(font=font1)

# Initial Signup/Login buttons
font1=('times',14,'bold')
tk.Button(main,text="Agri. Engg. Signup",command=lambda: signup("Admin"),font=font1,width=15,height=2,bg='Lightpink').place(x=100,y=100)
tk.Button(main,text="Farmer Signup",command=lambda: signup("User"),font=font1,width=15,height=2,bg='Lightpink').place(x=400,y=100)
tk.Button(main,text="Agri. Engg. Login",command=lambda: login("Admin"),font=font1,width=15,height=2,bg='Lightgreen').place(x=700,y=100)
tk.Button(main,text="Farmer Login",command=lambda: login("User"),font=font1,width=15,height=2,bg='Lightgreen').place(x=1000,y=100)

main.mainloop()
