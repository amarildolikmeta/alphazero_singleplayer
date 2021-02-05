from trading_paper.models import Model
import math
import matplotlib.pyplot as plt
import keras
import pandas as pd
import numpy as np
from keras.models import Sequential
from keras.layers import Dense
from keras.layers import LSTM
from keras.layers import Dropout
from keras.layers import *
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split
from keras.callbacks import EarlyStopping


class LossHistory(keras.callbacks.Callback):
    def on_train_begin(self, logs={}):
        self.losses = []

    def on_batch_end(self, batch, logs={}):
        self.losses.append(logs.get('loss'))


class LSTMKeras(Model):
    def __init__(
            self,
            learning_rate,
            num_layers,
            size,
            size_layer,
            output_size,
            dropout_rate=0.1,
            window=5
    ):

        model = Sequential()  # Adding the first LSTM layer and some Dropout regularisation
        if num_layers == 1:
            lstm, state_h, state_c = LSTM(units=size_layer, return_sequences=False, return_state=True, stateful=True,
                                          input_shape=(window, size), batch_size=1)
            self.lstm = lstm
            model.add(lstm)
            model.add(Dropout(1 - dropout_rate))
        else:
            model.add(LSTM(units=size_layer, return_sequences=True, input_shape=(window, size), batch_size=1))
            model.add(Dropout(1 - dropout_rate))
            for i in range(num_layers - 2):
                model.add(LSTM(units=size_layer, return_sequences=True))
                model.add(Dropout(1 - dropout_rate))
            lstm = LSTM(units=num_layers, return_state=False, stateful=True)
            self.lstm = lstm
            model.add(lstm)
            model.add(Dropout(1 - dropout_rate))
        state = self.get_state()
        model.add(Dense(units=output_size))
        opt = keras.optimizers.Adam(learning_rate=learning_rate)
        # Compiling the RNN
        model.compile(optimizer=opt, loss='mean_squared_error')
        self.model = model

    def initialize(self):
        pass

    def update(self, batch_x, batch_y, state):
        if len(batch_x.shape) == 2:
            batch_x = np.expand_dims(
                batch_x, axis=0
            )
        elif len(batch_x.shape) != 3:
            raise Exception("Provide a window of observations")
        assert batch_x.shape[0] == batch_y.shape[0], "Batch doesn't match"
        history = LossHistory()
        self.lstm.reset_states(states=state)
        self.model.fit(batch_x, batch_y, epochs=100, batch_size=batch_x.shape[0], callbacks=[history])
        logits = None
        state = self.get_state()
        loss = history.losses
        return logits, state, loss

    def forward(self, batch_x, state, stochastic=False):
        if len(batch_x.shape) == 2:
            batch_x = np.expand_dims(
                batch_x, axis=0
            )
        elif len(batch_x.shape) != 3:
            raise Exception("Provide a window of observations")
        self.lstm.reset_states(states=state)
        out_logits = self.model.predict(batch_x)
        state = self.get_state()
        return out_logits, state

    def close(self):
        self.sess.close()

    def save(self, model_path):
        pass

    def load(self, model_path):
        pass

    def get_init_state(self):
        return self.get_state()

    def get_state(self):
        return [keras.backend.eval(x) for x in self.lstm.states]

    def close(self):
        pass
# # Fitting the RNN to the Training set
# model.fit(X_train, y_train, epochs = 100, batch_size=32)