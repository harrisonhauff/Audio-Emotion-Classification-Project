# Brief

The Goal of this project was to develop and deploy a full machine learning pipeline that ingests data, trains and saves a model, serves predictions for new audio via API, verifies the workflow with tests, and packages the application and its dependancies in a container. I wanted to tackle something foreign to my studies by taking on an audio related problem, being recognising emotion in speech. With speech activated technologies becoming more and more popular, determining how products should respond not only by the content of the requests but also by the emotion they are expressed in would allow for improved applications of these devices. Up until this point, applying machine learning models has been through either solving data science related problems or the exploration of such models, both being done in a Jupyter environment. Developing this project in a modular codebase was a challenge with its unfamiliarity, but in practice allowed for effective workflow between the stages of ingestion and model training. 

# ingestion.py

So far, Managing Data ingestion, I have focused on loading the training data sourced from kaggle, ensuring it is labelled so that effective model training can be completed. Additionally, I added a file type check, as well as utilising pydub's AudioSegment, to convert files ingested via API to be of any audio file type.



# randomforrest.py

The first model I considered for this problem was the random forrest classifier. Having worked with it before in other projects, as well as training models before, the general practice of training was familiar. I also wanted to explore what model parameters would be ideal for this problem, as an audio related problem like this one is new to me. Utilising GridSearchCV, I was able to use a dictionary of plausible param values for multiple parameters. Getting the modular codebase to work effectively between ingestion and model training was a challenge, although mainly related to the unfamiliarity with the design principal.
