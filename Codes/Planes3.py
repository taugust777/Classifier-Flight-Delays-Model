#In the planes2 notebook, a balanced weight was applied to the binary classes
#This helped the model make predictions that weren't just no delay
#Now, the aim is to improve the predictive nature of the model
#The first step is to run a Grid Search to look for the best model hyperparameters
#Iteration 3 in this notebook will perform this Grid Search

#Make sure to load the required packages from the script: "Packages.py"

# Load the data again
train_data = pd.read_csv("/share/ESCI446/Project_Datasets/Flight_Delays/train.csv", delimiter = ",")
test_data = pd.read_csv("/share/ESCI446/Project_Datasets/Flight_Delays/test.csv", delimiter = ",")

#________________________________________________________________________________________________________________
#Then, once again, drop non-numeric values

numeric_train_data = train_data.drop(columns = ["CARRIER_NAME", "PREVIOUS_AIRPORT", "DEP_TIME_BLK", "DEPARTING_AIRPORT",])

#________________________________________________________________________________________________________________
#Now define the training data and test data
x_values = numeric_train_data.drop(columns = ["DEP_DEL15"])
y_values = numeric_train_data["DEP_DEL15"]

x_train, x_test, y_train, y_test = train_test_split(x_values, y_values, test_size = 0.20, random_state = 7)

#________________________________________________________________________________________________________________
#Now the hyperparameters will be tested by defining a parameter grid
#The model will run k times with k folds, and each will be averaged and scored
#The best one is selected
#First, define the parameter grid (keep the class_weight argument)

model_tree = Pipeline(steps = [("tree", DecisionTreeClassifier(class_weight = "balanced"))])

parameter_grid = [{"tree__max_depth" : [4, 7, 10, 14, 18], "tree__min_samples_leaf": [50, 200, 500]}]

#Then cross-validate and score

k = 3
classifier = GridSearchCV(estimator = model_tree, param_grid = parameter_grid, cv = k, scoring = "f1", n_jobs = -1)

#Then execute the grid search
classifier.fit(x_train, y_train)

#Print out the best hyperparameters
print(classifier.best_estimator_)
print(classifier.best_params_)

y_predict = classifier.predict(x_test)

#________________________________________________________________________________________________________________
#Now can examine the resulting confusion matrix for iteration 3

def show_confusion_matrix(test, predict, title = "Confusion Matrix", normalize = "all", labels = ["No Delay", "Delay"], 
                          figsize = (5, 4)):
    cm = confusion_matrix(test, predict, normalize = normalize)
    disp = ConfusionMatrixDisplay(confusion_matrix = cm, display_labels = labels)
    
    fig, ax = plt.subplots(figsize = figsize)
    disp.plot(cmap = "Oranges", ax = ax, values_format = ".1%")
    
    ax.set_title(title)
    plt.tight_layout()  
    plt.show()
    
    d, b, c, a = cm.flatten()
    return a, b, c, d

tp, fp, fn, tn = show_confusion_matrix(y_test, y_predict, title = "Iteration 3")

#________________________________________________________________________________________________________________
#Lastly, include the ROC curve

from sklearn.metrics import RocCurveDisplay

disp = RocCurveDisplay.from_estimator(classifier, x_test, y_test, pos_label = 1)
disp.line_.set_color("darkorange")

plt.plot([0, 1], [0, 1], color = "black")
plt.title("Iteration 3: ROC Curve")
plt.legend()
plt.grid(True)
plt.show()

#________________________________________________________________________________________________________________
#Print the recall, precision, and F1 scores

print(f"Precision: {precision_score(y_test, y_predict):.4f}")
print(f"Recall:    {recall_score(y_test, y_predict):.4f}")
print(f"F1-Score:  {f1_score(y_test, y_predict):.4f}")
