import pandas as pd
import numpy as np
from tensorflow import keras
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from sklearn.model_selection import train_test_split
import os
import joblib # Pentru salvarea pre-procesorului

# Căile către datele MovieLens 
RATINGS_PATH = "data/movielens/rating.csv"
MOVIES_PATH = "data/movielens/movie.csv"

# Calea unde vom salva modelul antrenat și obiectele de mapare
MODEL_DIR = "models/recommender"
os.makedirs(MODEL_DIR, exist_ok=True)

def load_data():
    """Încarcă datele de rating și filmele."""
    if not os.path.exists(RATINGS_PATH):
        raise FileNotFoundError(f"Ratings file not found: {RATINGS_PATH}")

    ratings_df = pd.read_csv(RATINGS_PATH)
    return ratings_df

def preprocess_data(ratings_df):
    """
    Creează Matricea Utilizator-Articol (User-Item Matrix).
    
    Această matrice este parțial completată, iar autoencoderul va învăța
    să prezică ratingurile lipsă (sau necunoscute).
    """
    
    # 1. Pivotarea datelor pentru a crea matricea
    # Umplem valorile lipsă (unde nu există rating) cu 0.
    user_movie_matrix = ratings_df.pivot_table(
        index='userId', 
        columns='movieId', 
        values='rating'
    ).fillna(0)
    
    # 2. Maparea ID-urilor (pentru a le putea folosi în acțiuni)
    user_to_index = {user_id: i for i, user_id in enumerate(user_movie_matrix.index)}
    index_to_movie = {i: movie_id for i, movie_id in enumerate(user_movie_matrix.columns)}

    # 3. Conversia la numpy array pentru antrenare
    X = user_movie_matrix.values
    
    # Salvează obiectele de mapare (pentru a le folosi în actions.py)
    joblib.dump(user_to_index, os.path.join(MODEL_DIR, "user_to_index.pkl"))
    joblib.dump(index_to_movie, os.path.join(MODEL_DIR, "index_to_movie.pkl"))

    return X, user_movie_matrix.shape[1] # Returnează matricea și numărul de filme

def limit_users(ratings_df, max_users: int):
    """Reduce dataset-ul la primii `max_users` utilizatori (după userId sortat)."""
    if not max_users:
        return ratings_df
    unique_users = sorted(ratings_df['userId'].unique())
    keep = set(unique_users[:max_users])
    return ratings_df[ratings_df['userId'].isin(keep)]
def create_autoencoder_model(input_size, latent_dim=100):
    """Definește modelul de autoencoder cu strat latent."""
    
    model = Sequential(name="Autoencoder_Recommender")
    
    # Encoder: Comprimă input-ul
    model.add(Dense(512, activation='relu', input_shape=(input_size,)))
    model.add(Dense(256, activation='relu'))
    
    # Stratul Latent (Inima modelului)
    model.add(Dense(latent_dim, activation='relu', name='latent_layer'))
    
    # Decoder: Reconstruiește input-ul din stratul latent
    model.add(Dense(256, activation='relu'))
    model.add(Dense(512, activation='relu'))
    
    # Output: Trebuie să aibă aceeași dimensiune ca input-ul (numărul de filme)
    # Folosim activarea liniară sau sigmoidă (dacă ratingurile sunt normalizate între 0 și 1)
    model.add(Dense(input_size, activation='linear')) 
    
    model.compile(optimizer='adam', loss='mse') # Mean Squared Error (MSE) pentru ratinguri

    return model

def train_model(X, input_size, epochs: int = 10, latent_dim: int = 100):
    """Antrenează modelul pe matricea utilizator-articol.

    Parametri:
    - epochs: numărul de epoci
    - latent_dim: dimensiunea stratului latent
    """

    # Împărțirea datelor (opțional, dar recomandat)
    X_train, X_test = train_test_split(X, test_size=0.1, random_state=42)

    model = create_autoencoder_model(input_size, latent_dim=latent_dim)
    model.summary()

    print("\n--- Începe antrenarea Autoencoder-ului ---")

    # X_train este folosit atât ca input, cât și ca output (Y)
    history = model.fit(
        X_train,
        X_train,
        epochs=epochs,
        batch_size=32,
        validation_data=(X_test, X_test),
        verbose=1,
    )
    return model

def save_model(model):
    """Salvează modelul antrenat în directorul specificat."""
    model_path = os.path.join(MODEL_DIR, "autoencoder_model.h5")
    model.save(model_path)
    print(f"\nModel salvat cu succes la: {model_path}")

def main():
    """Funcția principală pentru a rula procesul de antrenare."""
    import argparse

    parser = argparse.ArgumentParser(description="Train autoencoder recommender")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--latent-dim", type=int, default=100)
    parser.add_argument("--max-users", type=int, default=None, help="Limit number of unique users for quicker runs")
    parser.add_argument("--model-dir", type=str, default=MODEL_DIR)
    args = parser.parse_args()

    print("--- Pasul 1: Încărcare date ---")
    try:
        ratings_df = load_data()
    except FileNotFoundError as e:
        print(f"Eroare: {e}")
        print("Verifică că fișierul există și rulează din directorul proiectului.")
        return

    if args.max_users:
        print(f"--- Limitare la primele {args.max_users} utilizatori pentru testare ---")
        ratings_df = limit_users(ratings_df, args.max_users)

    # 2. Pre-procesarea (Crearea matricei)
    print("--- Pasul 2: Pre-procesare (Matricea User-Item) ---")
    X, input_size = preprocess_data(ratings_df)

    # 3. Antrenarea
    print(f"--- Pasul 3: Antrenare Autoencoder (Input: {input_size}, latent: {args.latent_dim}, epochs: {args.epochs}) ---")
    model = train_model(X, input_size, epochs=args.epochs, latent_dim=args.latent_dim)

    # 4. Salvarea
    print("--- Pasul 4: Salvare model ---")
    os.makedirs(args.model_dir, exist_ok=True)
    model_path = os.path.join(args.model_dir, "autoencoder_model.h5")
    model.save(model_path)
    print(f"Model salvat cu succes la: {model_path}")

    print("\nProcesul de antrenare finalizat.")


if __name__ == "__main__":
    main()
    