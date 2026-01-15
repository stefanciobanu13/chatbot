from rasa_sdk import Action, Tracker
from rasa_sdk.executor import CollectingDispatcher

class ActionRecomandare(Action):
    def name(self):
        return "action_recomandare"

    def run(self, dispatcher, tracker, domain):
        dispatcher.utter_message(
            text="Recomandarea ta este: Movie A, Movie B"
        )
        return []
