import warnings
warnings.filterwarnings("ignore", category = FutureWarning)

import os
import keras
import h5py
import librosa
import itertools
import numpy as np
import matplotlib.pyplot as plt
from collections import OrderedDict

from keras.utils import to_categorical
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix

from keras.models import Sequential
from keras.layers import Dense
from keras.layers import Activation
from keras.layers import Flatten
from keras.layers import Input
from keras.layers import Dropout
from keras.models import Model
from keras.applications.vgg16 import VGG16
from tensorflow.keras.callbacks import EarlyStopping

"""
@description: Method to split a song into multiple songs using overlapping windows
"""
def splitsongs(X, y, window = 0.1, overlap = 0.5):
    # Empty lists to hold our results
    temp_X = []
    temp_y = []

    # Get the input song array size
    xshape = X.shape[0]
    chunk = int(xshape*window)
    offset = int(chunk*(1.-overlap))
    
    # Split the song and create new ones on windows
    spsong = [X[i:i+chunk] for i in range(0, xshape - chunk + offset, offset)]
    for s in spsong:
        temp_X.append(s)
        temp_y.append(y)

    return np.array(temp_X), np.array(temp_y)

"""
@description: Method to convert a list of songs to a np array of melspectrograms
"""
def to_melspectrogram(songs, n_fft = 1024, hop_length = 512):
    # Transformation function
    melspec = lambda x: librosa.feature.melspectrogram(x, n_fft = n_fft,
        hop_length = hop_length)[:,:,np.newaxis]

    # map transformation of input songs to melspectrogram using log-scale
    tsongs = map(melspec, songs)
    return np.array(list(tsongs))

def read_data(src_dir, genres, song_samples, spec_format, debug = True):    
    # Empty array of dicts with the processed features from all files
    arr_specs = []
    arr_genres = []

    # Read files from the folders
    for x,_ in genres.items():
        folder = src_dir + x
        
        for root, subdirs, files in os.walk(folder):
            for file in files:
                # Read the audio file
                file_name = folder + "/" + file
                signal, sr = librosa.load(file_name)
                if len(signal) < song_samples:
                    print('Error in {}\nNum of samples ( >= {}): {}'.format(file_name, song_samples, len(signal)))
                signal = signal[:song_samples]
                
                # Debug process
                if debug:
                    print("Reading file: {}".format(file_name))
                
                # Convert to dataset of spectograms/melspectograms
                signals, y = splitsongs(signal, genres[x])
                
                # Convert to "spec" representation
                specs = spec_format(signals)
                
                # Save files
                arr_genres.extend(y)
                arr_specs.extend(specs)
                
                
    return np.array(arr_specs), np.array(arr_genres)

# Parameters
gtzan_dir = './gtzan/'
song_samples = 660000
genres = {'metal': 0, 'disco': 1, 'classical': 2, 'hiphop': 3, 'jazz': 4, 
          'country': 5, 'pop': 6, 'blues': 7, 'reggae': 8, 'rock': 9}

# Read the data
# X, y = read_data(gtzan_dir, genres, song_samples, to_melspectrogram, debug=True)
# np.save('./data/x_gtzan_npy.npy', X)
# np.save('./data/y_gtzan_npy.npy', y)

X = np.load('./data/x_gtzan_npy.npy')
y = np.load('./data/y_gtzan_npy.npy')
# One hot encoding of the labels
y = to_categorical(y)
X_stack = np.squeeze(np.stack((X,) * 3, -1))
X_stack.shape
X_train, X_test, y_train, y_test = train_test_split(X_stack, y, test_size=0.3, random_state=42, stratify = y)
print(X_train.shape, X_test.shape, y_train.shape, y_test.shape)

# Histogram for train and test 
values, count = np.unique(np.argmax(y_train, axis=1), return_counts=True)
plt.bar(values, count)

values, count = np.unique(np.argmax(y_test, axis=1), return_counts=True)
plt.bar(values, count)
plt.show()

# Model Definition
input_shape = X_train[0].shape
num_genres = 10

def cnn_vgg16(input_shape, num_genres, freezed_layers):
    input_tensor = Input(shape=input_shape)
    vgg16 = VGG16(include_top=False, weights='imagenet',
                  input_tensor=input_tensor)

    top = Sequential()
    top.add(Flatten(input_shape=vgg16.output_shape[1:]))
    top.add(Dense(256, activation='relu'))
    top.add(Dropout(0.5))
    top.add(Dense(num_genres, activation='softmax'))

    model = Model(inputs=vgg16.input, outputs=top(vgg16.output))
    for layer in model.layers[:freezed_layers]:
        layer.trainable = False

    return model

model = cnn_vgg16(input_shape, num_genres, 5)
print("Creating EarlyStopping Callback ...")
early_stopping_callback = EarlyStopping(monitor='val_acc', patience=5)
model.summary()

model.compile(loss=keras.losses.categorical_crossentropy,
              optimizer=keras.optimizers.Adam(),
              metrics=['accuracy'])

hist = model.fit(X_train, y_train,
          batch_size=128,
          epochs=1000,
          verbose=1,
          validation_data=(X_test, y_test),
          shuffle=True,
          callbacks=[early_stopping_callback])
print("Learning stoped on epoch:", early_stopping_callback.stopped_epoch)
score = model.evaluate(X_test, y_test, verbose=0)
print("val_loss = {:.3f} and val_acc = {:.3f}".format(score[0], score[1]))

def prediction():
    import imp
    import librosa
    import numpy as np
    from keras.models import load_model

    genres = {0: "metal", 1: "disco", 2: "classical", 3: "hiphop", 4: "jazz", 
                5: "country", 6: "pop", 7: "blues", 8: "reggae", 9: "rock"}
    song_samples = 660000

    def load_song(filepath):
        y, sr = librosa.load(filepath)
        y = y[:song_samples]
        return y, sr

    def splitsongs(X, window = 0.1, overlap = 0.5):
        temp_X = []

        xshape = X.shape[0]
        chunk = int(xshape*window)
        offset = int(chunk*(1.-overlap))

        spsong = [X[i:i+chunk] for i in range(0, xshape - chunk + offset, offset)]
        for s in spsong:
            temp_X.append(s)

        return np.array(temp_X)

    def to_melspec(signals):
        melspec = lambda x : librosa.feature.melspectrogram(x, n_fft=1024, hop_length=512)[:, :, np.newaxis]
        spec_array = map(melspec, signals)          
        return np.array(list(spec_array))
        
    def get_genre(path, debug=False):
        model = load_model('./weights/genres_full_vgg16.h5')
        
        y = load_song(path)[0]
        predictions = []
        spectro = []
        signals = splitsongs(y)
        spec_array = to_melspec(signals)
        spectro.extend(spec_array)
        spectro = np.array(spectro)
        spectro = np.squeeze(np.stack((spectro,)*3,-1))

        pr = np.array(model.predict(spectro))
        predictions = np.argmax(pr, axis=1)
        if debug:
            print('Load audio:', path)
            print("\nFull Predictions:")
            for p in pr: print(list(p))
            print("\nPredictions:\n{}".format(predictions))
            print("Confidences:\n{}".format([round(x, 2) for x in np.amax(pr, axis=1)]))
            print("\nOutput Predictions:\n{}\nPredicted class:".format(np.mean(pr, axis=0)))
        
        return genres[np.bincount(predictions).argmax()] # list(np.mean(pr, axis=0))

    if __name__ == '__main__':
        print(get_genre('./audios/classical_music.mp3', True))
