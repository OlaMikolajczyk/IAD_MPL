import numpy as np
import matplotlib.pyplot as plt

np.random.seed(42)

X = np.array([[1,0,0,0],
              [0,1,0,0],
              [0,0,1,0],
              [0,0,0,1]], dtype=float)
Z = X.copy()

def sigmoid(s):
    return 1.0 / (1.0 + np.exp(-s))

def sigmoid_derivative_from_output(y):
    return y * (1 - y)

def forward_pass(x, W1, W2, use_output_bias=True):
    """Oblicza wyjście sieci dla jednego przykładu."""
    hidden = W1.dot(x)
    if use_output_bias:
        hidden_with_bias = np.concatenate([hidden, [1.0]])
    else:
        hidden_with_bias = hidden
    y = sigmoid(W2.dot(hidden_with_bias))
    return y

def train_mlp(eta, epochs, w_range, use_output_bias=True, label=""):
    w1_min, w1_max = w_range
    W1 = np.random.uniform(w1_min, w1_max, size=(2, 4))
    if use_output_bias:
        W2 = np.random.uniform(w1_min, w1_max, size=(4, 3))
    else:
        W2 = np.random.uniform(w1_min, w1_max, size=(4, 2))

    losses = []
    for ep in range(1, epochs+1):
        epoch_loss = 0.0
        for n in range(X.shape[0]):
            x = X[n]
            z = Z[n]

            hidden = W1.dot(x)
            if use_output_bias:
                hidden_with_bias = np.concatenate([hidden, [1.0]])
            else:
                hidden_with_bias = hidden
            s = W2.dot(hidden_with_bias)
            y = sigmoid(s)

            output_error_signal = sigmoid_derivative_from_output(y) * (z - y)
            if use_output_bias:
                W2_nobias = W2[:, :2]
            else:
                W2_nobias = W2
            delta_hidden = np.sum(W2_nobias * output_error_signal[:, None], axis=0)

            for i in range(2):
                for j in range(4):
                    W1[i,j] += eta * delta_hidden[i] * x[j]
            for i in range(4):
                for j in range(hidden_with_bias.size):
                    W2[i,j] += eta * output_error_signal[i] * hidden_with_bias[j]

            epoch_loss += 0.5 * np.sum((z - y)**2)

        losses.append(epoch_loss)

        if ep == 1 or ep % 500 == 0: 
            print(f"[{label}] Epoka {ep} Loss: {epoch_loss}")
            print("-------------")

    print(f"\n[{label}] Wyniki końcowe:")
    for i, x in enumerate(X):
        y_pred = forward_pass(x, W1, W2, use_output_bias)
        print(f"Wejście {i+1}: {x}  →  Wyjście sieci: {np.round(y_pred, 3)}")
        
    print("\n")
    return W1, W2, np.array(losses)


eta = 0.5
epochs = 3000
w_range = (-0.7, 0.7)

W1_bias, W2_bias, loss_bias = train_mlp(eta=eta, epochs=epochs, w_range=w_range, use_output_bias=True, label="z BIAS-em")
W1_nobias, W2_nobias, loss_nobias = train_mlp(eta=eta, epochs=epochs, w_range=w_range, use_output_bias=False, label="bez BIAS-u")

plt.figure()
plt.plot(loss_bias, label="z BIAS-em")
plt.plot(loss_nobias, label="bez BIAS-u")
plt.title('Porównanie błędu uczenia (SSE)')
plt.xlabel('Epoka')
plt.ylabel('Suma błędów')
plt.legend()
plt.grid(True)
plt.show()
