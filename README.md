Machine Learning Pipeline that ingests audio data, preprocesses it for classification models, with the goal of discerning emotion given audio. Hopefully useful in voice recognition contexts, or other vocal classification contexts.



# Ingestion.py

So far, Managing Data ingestion, I have focused on loading the training data sourced from kaggle, ensuring it is labelled so that effective model training can be completed. Additionally, I added a file type check, as well as utilising pydub's AudioSegment, to convert files ingested via API to be of any audio file type.
