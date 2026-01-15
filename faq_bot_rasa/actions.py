from typing import Any, Text, Dict, List
from rasa_sdk import Action, Tracker
from rasa_sdk.executor import CollectingDispatcher
from rasa_sdk.events import SlotSet
import pandas as pd

MOVIES_PATH = "data/movielens/movie.csv"


class ActionRecomandare(Action):
    def name(self) -> Text:
        return "action_recomandare"

    def run(self, dispatcher: CollectingDispatcher, tracker: Tracker, domain: Dict[Text, Any]) -> List[Dict[Text, Any]]:
        recomandari = ["Movie A", "Movie B", "Movie C"]
        dispatcher.utter_message(text=f"Recomandarile tale: {', '.join(recomandari)}")
        return []


class ActionRecommendMovies(Action):
    def name(self) -> Text:
        return "action_recommend_movies"

    def run(self, dispatcher: CollectingDispatcher, tracker: Tracker, domain: Dict[Text, Any]) -> List[Dict[Text, Any]]:
        # extragem genul din mesaj
        genre = next(tracker.get_latest_entity_values("genre"), None)

        try:
            movies_df = pd.read_csv(MOVIES_PATH)
        except Exception:
            dispatcher.utter_message(text="Îmi pare rău, nu pot accesa lista de filme acum.")
            return []

        if not genre:
            # Dacă utilizatorul nu a oferit un gen, afișăm genurile disponibile
            try:
                genres_series = movies_df['genres'].dropna().str.split('|')
                genres_set = {g.strip() for sub in genres_series for g in sub if g}
                genres_list = sorted(genres_set)
            except Exception:
                dispatcher.utter_message(text="Spune-mi un gen de film (ex: horror, comedy, action).")
                return []

            # Limităm lista pentru afișare
            display = ', '.join(genres_list[:20])
            more = len(genres_list) - 20
            if more > 0:
                dispatcher.utter_message(text=f"Spune-mi un gen de film. Genuri disponibile (exemple): {display} și altele {more}.")
            else:
                dispatcher.utter_message(text=f"Spune-mi un gen de film. Genuri disponibile: {display}.")
            return []

        filtered_movies = movies_df[movies_df["genres"].str.contains(genre, case=False, na=False)]

        if filtered_movies.empty:
            dispatcher.utter_message(text=f"Nu am găsit filme pentru genul {genre}.")
            return []

        recomandari = filtered_movies.head(3)["title"].tolist()
        dispatcher.utter_message(text=f"Filmele {genre} pe care ți le recomand sunt: {', '.join(recomandari)}")

        return [SlotSet("genre", genre)]
