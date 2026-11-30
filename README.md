# Brief

The Goal of this project was to develop and deploy a full machine learning pipeline that ingests data, trains and saves a model, serves predictions for new audio via API, verifies the workflow with tests, and packages the application and its dependancies in a container. I wanted to tackle something foreign to my studies by taking on an audio related problem, being recognising emotion in speech. With speech activated technologies becoming more and more popular, determining how products should respond not only by the content of the requests but also by the emotion they are expressed in would allow for improved applications of these devices.

# Ingestion.py

So far, Managing Data ingestion, I have focused on loading the training data sourced from kaggle, ensuring it is labelled so that effective model training can be completed. Additionally, I added a file type check, as well as utilising pydub's AudioSegment, to convert files ingested via API to be of any audio file type.
