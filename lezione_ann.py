# ============================================================
# MODULO 4 - LEZIONE 1
# RETI NEURALI ARTIFICIALI (ANN)
#
# Obiettivo:
# 1. Comprendere un singolo neurone artificiale.
# 2. Collegare piu' neuroni in una piccola rete.
# 3. Calcolare la Loss.
# 4. Comprendere Backpropagation e Gradient Descent.
#
# Questo e' un esempio didattico con numeri scelti manualmente.
# Non e' ancora una rete neurale addestrata su un dataset reale.
# ============================================================


# ============================================================
# 1. FUNZIONI DI ATTIVAZIONE
# ============================================================

def relu(valore):
    """Restituisce 0 se il valore e' negativo, altrimenti il valore stesso."""
    return max(0, valore)


def derivata_relu(valore):
    """Derivata di ReLU: 1 se il valore e' positivo, altrimenti 0."""
    return 1.0 if valore > 0 else 0.0


# ============================================================
# 2. FUNZIONE GENERALE PER UN NEURONE CON DUE INPUT
# ============================================================

def neurone(input_1, input_2, peso_1, peso_2, bias):
    """Calcola somma pesata e output dopo ReLU.

    Restituisce due valori:
    - z: somma pesata prima della funzione di attivazione;
    - output: risultato dopo l'applicazione di ReLU.
    """
    z = input_1 * peso_1 + input_2 * peso_2 + bias
    output = relu(z)
    return z, output


# ============================================================
# 3. VERIFICA DELLA FUNZIONE ReLU
# ============================================================

print("\n" + "=" * 60)
print("3. VERIFICA DELLA FUNZIONE ReLU")
print("=" * 60)

print("ReLU(-1) =", relu(-1))  # 0
print("ReLU(0)  =", relu(0))   # 0
print("ReLU(5)  =", relu(5))   # 5


# ============================================================
# 4. COSTRUZIONE DEL PRIMO HIDDEN LAYER
# ============================================================

print("\n" + "=" * 60)
print("4. PRIMO HIDDEN LAYER: DUE NEURONI")
print("=" * 60)

# I due input iniziali sono condivisi dai due neuroni.
input_1 = 2.0
input_2 = 3.0

# Parametri del primo neurone nascosto.
peso_1_neurone_1 = 0.5
peso_2_neurone_1 = -1.0
bias_neurone_1 = 1.0

# Parametri del secondo neurone nascosto.
peso_1_neurone_2 = 1.0
peso_2_neurone_2 = 0.5
bias_neurone_2 = 0.0

# Calcoliamo somma pesata e output di ciascun neurone.
z_neurone_1, output_neurone_1 = neurone(
    input_1,
    input_2,
    peso_1_neurone_1,
    peso_2_neurone_1,
    bias_neurone_1
)

z_neurone_2, output_neurone_2 = neurone(
    input_1,
    input_2,
    peso_1_neurone_2,
    peso_2_neurone_2,
    bias_neurone_2
)

# L'output dei due neuroni forma l'output dell'hidden layer.
output_hidden_layer = [output_neurone_1, output_neurone_2]

print("Somma pesata neurone 1:", z_neurone_1)
print("Output neurone 1:", output_neurone_1)
print("Somma pesata neurone 2:", z_neurone_2)
print("Output neurone 2:", output_neurone_2)
print("Output dell'hidden layer:", output_hidden_layer)


# ============================================================
# 5. SECONDO LAYER: NEURONE DI OUTPUT
# ============================================================

print("\n" + "=" * 60)
print("5. SECONDO LAYER: NEURONE DI OUTPUT")
print("=" * 60)

# Il neurone finale riceve i due valori prodotti dall'hidden layer.
# Per ora scegliamo manualmente pesi e bias.
peso_hidden_1_output = 0.8
peso_hidden_2_output = 0.2
bias_output = 0.1

# Il neurone calcola una previsione.
z_output, previsione = neurone(
    output_hidden_layer[0],
    output_hidden_layer[1],
    peso_hidden_1_output,
    peso_hidden_2_output,
    bias_output
)

print("Previsione iniziale:", previsione)


# ============================================================
# 6. ESPERIMENTO: MODIFICHIAMO MANUALMENTE UN PESO
# ============================================================

print("\n" + "=" * 60)
print("6. ESPERIMENTO: EFFETTO DEL PESO SULLA PREVISIONE")
print("=" * 60)

# Manteniamo uguali input, primo peso e bias.
# Cambiamo soltanto il peso collegato al secondo neurone nascosto.

for peso_di_prova in [0.2, 0.4, 0.5]:
    _, previsione_prova = neurone(
        output_hidden_layer[0],
        output_hidden_layer[1],
        peso_hidden_1_output,
        peso_di_prova,
        bias_output
    )
    print(f"Peso = {peso_di_prova:.2f} -> previsione = {previsione_prova:.4f}")


# ============================================================
# 7. LOSS: MISURIAMO L'ERRORE
# ============================================================

print("\n" + "=" * 60)
print("7. LOSS: MISURIAMO L'ERRORE")
print("=" * 60)

# Il target e' il risultato corretto che il neurone dovrebbe produrre.
target = 2.0

# Usiamo il peso 0.5 per il secondo collegamento.
peso_hidden_2_output = 0.5

z_output, previsione = neurone(
    output_hidden_layer[0],
    output_hidden_layer[1],
    peso_hidden_1_output,
    peso_hidden_2_output,
    bias_output
)

# Loss quadratica per questo singolo esempio.
loss_iniziale = (previsione - target) ** 2

print("Target:", target)
print("Previsione:", previsione)
print("Loss iniziale:", loss_iniziale)


# ============================================================
# 8. BACKPROPAGATION: CALCOLO DEI GRADIENTI
# ============================================================

print("\n" + "=" * 60)
print("8. BACKPROPAGATION: CALCOLO DEI GRADIENTI")
print("=" * 60)

# Partiamo dalla derivata della Loss rispetto alla previsione.
# Per Loss = (previsione - target)^2, la derivata e':
# 2 * (previsione - target).
gradiente_loss_previsione = 2 * (previsione - target)

# La previsione passa da ReLU. Moltiplichiamo quindi
# per la derivata di ReLU valutata sulla somma pesata z_output.
gradiente_z_output = (
    gradiente_loss_previsione * derivata_relu(z_output)
)

print("Gradiente della Loss rispetto alla previsione:", gradiente_loss_previsione)
print("Gradiente rispetto alla somma pesata di output:", gradiente_z_output)


# ============================================================
# 9. GRADIENTI DEI PARAMETRI DEL NEURONE DI OUTPUT
# ============================================================

# La derivata rispetto a ciascun peso e' il gradiente di z_output
# moltiplicato per l'input collegato a quel peso.
gradiente_peso_hidden_1_output = (
    gradiente_z_output * output_hidden_layer[0]
)
gradiente_peso_hidden_2_output = (
    gradiente_z_output * output_hidden_layer[1]
)

# Il bias entra nella somma pesata con coefficiente 1.
gradiente_bias_output = gradiente_z_output

print("Gradiente peso collegato al neurone 1:", gradiente_peso_hidden_1_output)
print("Gradiente peso collegato al neurone 2:", gradiente_peso_hidden_2_output)
print("Gradiente bias output:", gradiente_bias_output)


# ============================================================
# 10. BACKPROPAGATION VERSO L'HIDDEN LAYER
# ============================================================

# L'errore viene propagato ai neuroni precedenti attraverso
# i pesi che collegano l'hidden layer al neurone di output.
# Usiamo i pesi correnti, prima di aggiornarli.

gradiente_output_hidden_1 = (
    gradiente_z_output * peso_hidden_1_output
)
gradiente_output_hidden_2 = (
    gradiente_z_output * peso_hidden_2_output
)

# Attraversiamo le ReLU dei due neuroni nascosti.
# Il primo neurone aveva z negativo (-1): derivata ReLU = 0.
# Il secondo aveva z positivo (3.5): derivata ReLU = 1.

gradiente_z_neurone_1 = (
    gradiente_output_hidden_1 * derivata_relu(z_neurone_1)
)
gradiente_z_neurone_2 = (
    gradiente_output_hidden_2 * derivata_relu(z_neurone_2)
)

print("Gradiente dopo ReLU neurone 1:", gradiente_z_neurone_1)
print("Gradiente dopo ReLU neurone 2:", gradiente_z_neurone_2)


# ============================================================
# 11. GRADIENTI DEI PESI E BIAS DELL'HIDDEN LAYER
# ============================================================

# Neurone nascosto 1: la ReLU e' inattiva, quindi i gradienti
# dei suoi pesi e del suo bias sono zero per questo esempio.
gradiente_peso_1_neurone_1 = gradiente_z_neurone_1 * input_1
gradiente_peso_2_neurone_1 = gradiente_z_neurone_1 * input_2
gradiente_bias_neurone_1 = gradiente_z_neurone_1

# Neurone nascosto 2: la ReLU e' attiva, quindi il gradiente
# raggiunge i suoi pesi e il suo bias.
gradiente_peso_1_neurone_2 = gradiente_z_neurone_2 * input_1
gradiente_peso_2_neurone_2 = gradiente_z_neurone_2 * input_2
gradiente_bias_neurone_2 = gradiente_z_neurone_2

print("\nGradienti neurone nascosto 1:")
print("Peso 1:", gradiente_peso_1_neurone_1)
print("Peso 2:", gradiente_peso_2_neurone_1)
print("Bias:", gradiente_bias_neurone_1)

print("\nGradienti neurone nascosto 2:")
print("Peso 1:", gradiente_peso_1_neurone_2)
print("Peso 2:", gradiente_peso_2_neurone_2)
print("Bias:", gradiente_bias_neurone_2)


# ============================================================
# 12. GRADIENT DESCENT: AGGIORNIAMO TUTTI I PARAMETRI
# ============================================================

print("\n" + "=" * 60)
print("12. GRADIENT DESCENT: AGGIORNAMENTO DEI PARAMETRI")
print("=" * 60)

learning_rate = 0.01

# IMPORTANTE:
# Tutti i gradienti sono stati calcolati usando la stessa
# previsione e gli stessi parametri iniziali.
# Solo ora aggiorniamo contemporaneamente tutti i parametri.

# Aggiornamento dei parametri del neurone di output.
peso_hidden_1_output_nuovo = (
    peso_hidden_1_output - learning_rate * gradiente_peso_hidden_1_output
)
peso_hidden_2_output_nuovo = (
    peso_hidden_2_output - learning_rate * gradiente_peso_hidden_2_output
)
bias_output_nuovo = bias_output - learning_rate * gradiente_bias_output

# Aggiornamento dei parametri del primo neurone nascosto.
peso_1_neurone_1_nuovo = (
    peso_1_neurone_1 - learning_rate * gradiente_peso_1_neurone_1
)
peso_2_neurone_1_nuovo = (
    peso_2_neurone_1 - learning_rate * gradiente_peso_2_neurone_1
)
bias_neurone_1_nuovo = (
    bias_neurone_1 - learning_rate * gradiente_bias_neurone_1
)

# Aggiornamento dei parametri del secondo neurone nascosto.
peso_1_neurone_2_nuovo = (
    peso_1_neurone_2 - learning_rate * gradiente_peso_1_neurone_2
)
peso_2_neurone_2_nuovo = (
    peso_2_neurone_2 - learning_rate * gradiente_peso_2_neurone_2
)
bias_neurone_2_nuovo = (
    bias_neurone_2 - learning_rate * gradiente_bias_neurone_2
)

print("Pesi output aggiornati:", peso_hidden_1_output_nuovo, peso_hidden_2_output_nuovo)
print("Bias output aggiornato:", bias_output_nuovo)
print("Pesi neurone nascosto 1:", peso_1_neurone_1_nuovo, peso_2_neurone_1_nuovo)
print("Bias neurone nascosto 1:", bias_neurone_1_nuovo)
print("Pesi neurone nascosto 2:", peso_1_neurone_2_nuovo, peso_2_neurone_2_nuovo)
print("Bias neurone nascosto 2:", bias_neurone_2_nuovo)


# ============================================================
# 13. NUOVA FORWARD PROPAGATION: VERIFICHIAMO LA LOSS
# ============================================================

# Ricalcoliamo prima l'output dell'hidden layer usando
# i nuovi pesi e bias.

z_neurone_1_nuovo, output_neurone_1_nuovo = neurone(
    input_1,
    input_2,
    peso_1_neurone_1_nuovo,
    peso_2_neurone_1_nuovo,
    bias_neurone_1_nuovo
)

z_neurone_2_nuovo, output_neurone_2_nuovo = neurone(
    input_1,
    input_2,
    peso_1_neurone_2_nuovo,
    peso_2_neurone_2_nuovo,
    bias_neurone_2_nuovo
)

output_hidden_layer_nuovo = [
    output_neurone_1_nuovo,
    output_neurone_2_nuovo
]

# Il neurone finale usa i parametri appena aggiornati.
z_output_nuovo, previsione_nuova = neurone(
    output_hidden_layer_nuovo[0],
    output_hidden_layer_nuovo[1],
    peso_hidden_1_output_nuovo,
    peso_hidden_2_output_nuovo,
    bias_output_nuovo
)

loss_nuova = (previsione_nuova - target) ** 2

print("\nOutput hidden layer aggiornato:", output_hidden_layer_nuovo)
print("Nuova previsione:", previsione_nuova)
print("Loss prima dell'aggiornamento:", loss_iniziale)
print("Loss dopo l'aggiornamento:", loss_nuova)


# ============================================================
# 14. RIEPILOGO DEI QUATTRO CONCETTI FONDAMENTALI
# ============================================================

print("\n" + "=" * 60)
print("RIEPILOGO")
print("=" * 60)
print("1. Forward Propagation: la rete calcola una previsione.")
print("2. Loss Function: misura l'errore della previsione.")
print("3. Backpropagation: calcola i gradienti dei parametri.")
print("4. Gradient Descent: aggiorna pesi e bias usando i gradienti.")
