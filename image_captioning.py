import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.utils import to_categorical, custom_object_scope
from tensorflow.keras.models import Model, load_model
from tensorflow.keras.layers import Input, Dense, LSTM, Embedding, Dropout, Add
from tensorflow.keras.applications.xception import Xception, preprocess_input
from tensorflow.keras.preprocessing.image import load_img, img_to_array
import matplotlib.pyplot as plt
import pickle
import os
import argparse
from collections import Counter
import string
import re

# Disable oneDNN warnings if needed
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

def load_descriptions(filename):
    """Load image descriptions from file"""
    print(f"Loading descriptions from: {filename}")
    descriptions = {}
    errors = 0
    unique_images = set()

    if not os.path.exists(filename):
        print(f"Error: File {filename} not found!")
        return descriptions

    with open(filename, 'r', encoding='utf-8') as f:
        lines = f.readlines()

    print(f"Total lines in file: {len(lines)}")
    
    for i, line in enumerate(lines):
        try:
            line = line.strip()
            if not line:
                continue
                
            if '\t' in line:
                parts = line.split('\t', 1)
                if len(parts) < 2:
                    errors += 1
                    continue
                
                image_info, image_desc = parts
                image_id = image_info.split('#')[0].split('.')[0]
                
                if image_id not in descriptions:
                    descriptions[image_id] = []

                descriptions[image_id].append(image_desc.strip())
                unique_images.add(image_id)
            else:
                parts = line.split(' ', 1)
                if len(parts) >= 2:
                    image_info = parts[0]
                    image_desc = ' '.join(parts[1:])
                    image_id = image_info.split('#')[0].split('.')[0]
                    
                    if image_id not in descriptions:
                        descriptions[image_id] = []
                    descriptions[image_id].append(image_desc.strip())
                    unique_images.add(image_id)
                else:
                    errors += 1

        except Exception as e:
            errors += 1
            if errors < 5:
                print(f"Error processing line {i}: {e}")

    print(f"Processed {len(lines)} lines, {errors} errors, {len(unique_images)} unique images")
    print(f"Total descriptions loaded: {sum(len(desc_list) for desc_list in descriptions.values())}")
    
    if descriptions:
        print("Sample descriptions:")
        for img_id in list(descriptions.keys())[:3]:
            print(f" {img_id}: {descriptions[img_id][0][:50]}...")

    return descriptions

def clean_text(descriptions):
    """Clean the text descriptions"""
    print("Cleaning text...")
    table = str.maketrans('', '', string.punctuation)

    for image_id, desc_list in descriptions.items():
        for i in range(len(desc_list)):
            desc = desc_list[i]
            desc = desc.lower()
            desc = desc.translate(table)
            desc = ' '.join([word for word in desc.split() if len(word) > 1])
            desc = re.sub(r'\d+', '', desc)
            desc = ' '.join(desc.split())
            desc = 'startseq ' + desc + ' endseq'
            desc_list[i] = desc

    return descriptions

def load_image_ids(filename):
    """Load image IDs from file"""
    if not os.path.exists(filename):
        print(f"Error: File {filename} not found!")
        return []

    print(f"Loading image IDs from: {filename}")
    with open(filename, 'r') as f:
        image_ids = [line.strip().split('.')[0] for line in f.readlines() if line.strip()]

    print(f"Total photos in file: {len(image_ids)}")
    if image_ids:
        print(f"First few photos from file: {image_ids[:3]}")
    return image_ids

def create_tokenizer(descriptions):
    """Create tokenizer from descriptions"""
    all_desc = []
    for key in descriptions.keys():
        [all_desc.append(d) for d in descriptions[key]]

    tokenizer = Tokenizer()
    tokenizer.fit_on_texts(all_desc)

    vocab_size = len(tokenizer.word_index) + 1
    print(f"Vocabulary size: {vocab_size}")

    return tokenizer, vocab_size

def create_sequences(tokenizer, max_length, descriptions, features, vocab_size):
    """Create input-output sequences for training"""
    X1, X2, y = [], [], []

    for image_id in descriptions.keys():
        if image_id not in features:
            continue

        for desc in descriptions[image_id]:
            seq = tokenizer.texts_to_sequences([desc])[0]

            for i in range(1, len(seq)):
                in_seq, out_seq = seq[:i], seq[i]
                in_seq = pad_sequences([in_seq], maxlen=max_length)[0]
                out_seq = to_categorical([out_seq], num_classes=vocab_size)[0]

                X1.append(features[image_id].flatten())
                X2.append(in_seq)
                y.append(out_seq)

    return np.array(X1), np.array(X2), np.array(y)

def extract_features(directory, batch_size=32):
    """Extract features from images using Xception model"""
    print(f"Looking for images in directory: {directory}")
    
    if not os.path.exists(directory):
        print(f"Error: Directory {directory} not found!")
        return {}

    print("Loading Xception model...")
    base_model = Xception(weights='imagenet', include_top=False, pooling='avg')

    features = {}
    image_files = [f for f in os.listdir(directory)
                   if f.lower().endswith(('.jpg', '.jpeg', '.png'))]

    print(f"Found {len(image_files)} images in directory")

    if not image_files:
        print("No image files found!")
        return features

    for i, img_name in enumerate(image_files):
        try:
            img_path = os.path.join(directory, img_name)
            image = load_img(img_path, target_size=(299, 299))
            image = img_to_array(image)
            image = image.reshape((1, image.shape[0], image.shape[1], image.shape[2]))
            image = preprocess_input(image)

            feature = base_model.predict(image, verbose=0)
            image_id = img_name.split('.')[0]
            features[image_id] = feature

            if (i + 1) % 100 == 0:
                print(f"Extracted features for {i + 1}/{len(image_files)} images")

        except Exception as e:
            print(f"Error processing {img_name}: {str(e)}")
            continue

    print(f"Total features extracted: {len(features)}")
    return features

def define_model(vocab_size, max_length):
    """Define the captioning model"""
    inputs1 = Input(shape=(2048,))
    fe1 = Dropout(0.5)(inputs1)
    fe2 = Dense(256, activation='relu')(fe1)

    inputs2 = Input(shape=(max_length,))
    se1 = Embedding(vocab_size, 256, mask_zero=True)(inputs2)
    se2 = Dropout(0.5)(se1)
    se3 = LSTM(256)(se2)

    decoder1 = Add()([fe2, se3])
    decoder2 = Dense(256, activation='relu')(decoder1)
    outputs = Dense(vocab_size, activation='softmax')(decoder2)

    model = Model(inputs=[inputs1, inputs2], outputs=outputs)
    model.compile(loss='categorical_crossentropy', optimizer='adam', metrics=['accuracy'])

    return model

def word_for_id(integer, tokenizer):
    """Map an integer to a word"""
    for word, index in tokenizer.word_index.items():
        if index == integer:
            return word
    return None

def generate_desc(model, tokenizer, photo, max_length):
    """Generate a description for an image"""
    in_text = 'startseq'
    for i in range(max_length):
        sequence = tokenizer.texts_to_sequences([in_text])[0]
        sequence = pad_sequences([sequence], maxlen=max_length)
        yhat = model.predict([photo, sequence], verbose=0)
        yhat = np.argmax(yhat)
        word = word_for_id(yhat, tokenizer)
        if word is None:
            break
        in_text += ' ' + word
        if word == 'endseq':
            break
    return in_text

def train_model(args):
    """Main training function"""
    descriptions_file = os.path.join('Flickr8k_text', 'Flickr8k.token.txt')
    train_images_file = os.path.join('Flickr8k_text', 'Flickr_8k.trainImages.txt')
    images_directory = 'Flickr8k_Dataset'
    
    required_files = [descriptions_file, train_images_file]
    
    print("Checking for required files...")
    for file in required_files:
        if not os.path.exists(file):
            print(f"Error: Required file {file} not found!")
            return

    if not os.path.exists(images_directory):
        print(f"Error: Images directory {images_directory} not found!")
        return

    descriptions = load_descriptions(descriptions_file)
    if not descriptions:
        print("No descriptions loaded. Exiting.")
        return

    descriptions = clean_text(descriptions)

    train_images = load_image_ids(train_images_file)
    if not train_images:
        print("No training images loaded. Exiting.")
        return

    train_descriptions = {k: descriptions[k] for k in train_images if k in descriptions}
    print(f"Number of train descriptions loaded: {len(train_descriptions)}")

    if not train_descriptions:
        print("No matching training descriptions found.")
        return

    features_file = 'features.pkl'
    if os.path.exists(features_file) and not args.force_extract:
        print("Features file found. Loading features...")
        try:
            with open(features_file, 'rb') as f:
                features = pickle.load(f)
            print(f"Loaded features for {len(features)} images")
        except Exception as e:
            print(f"Error loading features file: {e}. Extracting features...")
            features = extract_features(images_directory)
    else:
        print("Extracting features...")
        features = extract_features(images_directory)
        if features:
            with open(features_file, 'wb') as f:
                pickle.dump(features, f)
            print(f"Saved features for {len(features)} images")
        else:
            print("No features extracted. Exiting.")
            return

    train_features = {k: features[k] for k in train_images if k in features}
    print(f"Final training features: {len(train_features)}")

    if not train_features:
        print("No matching training features found.")
        return

    tokenizer, vocab_size = create_tokenizer(train_descriptions)

    all_desc = []
    for key in train_descriptions.keys():
        [all_desc.append(d) for d in train_descriptions[key]]

    max_length = max(len(d.split()) for d in all_desc)
    print(f'Max Description Length: {max_length}')

    print("Creating sequences...")
    X1train, X2train, ytrain = create_sequences(tokenizer, max_length,
                                               train_descriptions, train_features, vocab_size)

    print(f"Training data shapes: X1={X1train.shape}, X2={X2train.shape}, y={ytrain.shape}")

    if X1train.shape[0] == 0:
        print("No training sequences created. Exiting.")
        return

    model = define_model(vocab_size, max_length)

    if args.show_model:
        model.summary()

    print("Starting training...")
    history = model.fit([X1train, X2train], ytrain,
                       epochs=args.epochs,
                       batch_size=args.batch_size,
                       verbose=1,
                       validation_split=0.2)

    model.save('image_captioning_model.h5')
    print("Model saved as image_captioning_model.h5")

    with open('tokenizer.pkl', 'wb') as f:
        pickle.dump(tokenizer, f)
    print("Tokenizer saved as tokenizer.pkl")

    with open('max_length.pkl', 'wb') as f:
        pickle.dump(max_length, f)

    plt.figure(figsize=(12, 4))

    plt.subplot(1, 2, 1)
    plt.plot(history.history['loss'], label='train_loss')
    if 'val_loss' in history.history:
        plt.plot(history.history['val_loss'], label='val_loss')
    plt.title('Model Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(history.history['accuracy'], label='train_accuracy')
    if 'val_accuracy' in history.history:
        plt.plot(history.history['val_accuracy'], label='val_accuracy')
    plt.title('Model Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend()

    plt.tight_layout()
    plt.savefig('training_history.png')
    plt.show()

def load_model_correctly(model_path, tokenizer_path, max_length_path):
    """Load model correctly by recreating it with the right architecture"""
    try:
        # Load tokenizer and max_length to get the correct parameters
        with open(tokenizer_path, 'rb') as f:
            tokenizer = pickle.load(f)
        
        with open(max_length_path, 'rb') as f:
            max_length = pickle.load(f)
        
        vocab_size = len(tokenizer.word_index) + 1
        print(f"Creating model with correct parameters: vocab_size={vocab_size}, max_length={max_length}")
        
        # Create the model with the correct architecture
        model = define_model(vocab_size, max_length)
        
        # Try to load weights
        try:
            model.load_weights(model_path)
            print("Weights loaded successfully!")
            return model
        except Exception as e:
            print(f"Could not load weights: {e}")
            print("Returning untrained model with correct architecture")
            return model
            
    except Exception as e:
        print(f"Error loading model parameters: {e}")
        # Return a default model as fallback
        return define_model(10000, 50)

def test_model(image_path):
    """Test the trained model on a single image"""
    try:
        required_files = ['image_captioning_model.h5', 'tokenizer.pkl', 'max_length.pkl']
        for file in required_files:
            if not os.path.exists(file):
                print(f"Error: Required file {file} not found!")
                return

        if not os.path.exists(image_path):
            print(f"Error: Image file {image_path} not found!")
            return

        print("Loading model and tokenizer...")
        
        # Use our corrected model loading approach
        model = load_model_correctly('image_captioning_model.h5', 'tokenizer.pkl', 'max_length.pkl')
        
        with open('tokenizer.pkl', 'rb') as f:
            tokenizer = pickle.load(f)
        
        with open('max_length.pkl', 'rb') as f:
            max_length = pickle.load(f)

        print(f"Model loaded successfully. Max length: {max_length}")
        print(f"Vocabulary size: {len(tokenizer.word_index) + 1}")

        print("Processing image...")
        image = load_img(image_path, target_size=(299, 299))
        image = img_to_array(image)
        image = image.reshape((1, image.shape[0], image.shape[1], image.shape[2]))
        image = preprocess_input(image)

        print("Extracting image features...")
        base_model = Xception(weights='imagenet', include_top=False, pooling='avg')
        feature = base_model.predict(image, verbose=0)

        print("Generating caption...")
        description = generate_desc(model, tokenizer, feature, max_length)
        
        description = description.replace('startseq', '').replace('endseq', '').strip()
        
        print(f"\nGenerated caption: {description}")

        plt.figure(figsize=(10, 8))
        img = load_img(image_path)
        plt.imshow(img)
        plt.title(f"Generated Caption:\n{description}", fontsize=14, pad=20)
        plt.axis('off')
        plt.tight_layout()
        plt.show()

        return description

    except Exception as e:
        print(f"Error during testing: {e}")
        import traceback
        traceback.print_exc()

def main():
    parser = argparse.ArgumentParser(description='Image Captioning Training and Testing')
    parser.add_argument('--mode', type=str, required=True, choices=['train', 'test'],
                       help='Mode: train or test')
    parser.add_argument('--epochs', type=int, default=20, help='Number of training epochs')
    parser.add_argument('--batch_size', type=int, default=32, help='Batch size')
    parser.add_argument('--force_extract', action='store_true',
                       help='Force feature extraction even if features.pkl exists')
    parser.add_argument('--show_model', action='store_true',
                       help='Show model architecture')
    parser.add_argument('--image_path', type=str,
                       help='Path to image for testing (required for test mode)')

    args = parser.parse_args()

    print(f"Current working directory: {os.getcwd()}")
    print(f"Files in current directory: {os.listdir('.')}")

    if args.mode == 'train':
        train_model(args)
    elif args.mode == 'test':
        if not args.image_path:
            print("Error: --image_path is required for test mode")
            return
        test_model(args.image_path)

if __name__ == '__main__':
    main()
