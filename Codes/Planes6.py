#Iteration 5 incorporated the random forest
#This showed improvement in both the F1 score and the ROC curve
#One thing that could be good to test is whether the hyperparameters for a single tree hold for the random forest
#In iteration 6, Grid Search is applied to determine the best hyperparameters for the 100-tree random forest

#Make sure to load the required packages from the script: "Packages.py"

#Load the data again
train_data = pd.read_csv("Your_File_Path_For_Train_Data", delimiter = ",")
test_data = pd.read_csv("Your_File_Path_For_Test_Data", delimiter = ",")

#________________________________________________________________________________________________________________________
#Then, once again, drop non-numeric values

numeric_train_data = train_data.drop(columns = ["CARRIER_NAME", "PREVIOUS_AIRPORT", "DEP_TIME_BLK", "DEPARTING_AIRPORT",])

#________________________________________________________________________________________________________________________
#Now define the training data and test data
x_values = numeric_train_data.drop(columns = ["DEP_DEL15"])
y_values = numeric_train_data["DEP_DEL15"]

x_train, x_test, y_train, y_test = train_test_split(x_values, y_values, test_size = 0.20, random_state = 7)

#________________________________________________________________________________________________________________________
#Now run the random forest with the Grid Search

#model_rf = Pipeline(steps = [("rf", RandomForestClassifier(n_estimators = 100, max_samples = 0.15, class_weight = "balanced"))])

#parameter_grid = [{"rf__max_depth" : [18, 24], "rf__min_samples_leaf": [50, 150]}]

# Then cross-validate and score

#k = 3
#classifier = GridSearchCV(estimator = model_rf, param_grid = parameter_grid, cv = k, scoring = "f1", n_jobs = -1)

#Then execute the grid search
#classifier.fit(x_train, y_train)

#print out the best hyperparameters
#print(classifier.best_estimator_)
#print(classifier.best_params_)

# The above commented-out code shows that the best max_depth is 24 while the best min_samples_leaf is 50, so use those

model_rf = Pipeline(steps = [("rf", RandomForestClassifier(n_estimators = 100, max_depth = 24,
                                                                                   min_samples_leaf = 50, 
                                                                                   class_weight = "balanced", 
                                                                                   n_jobs = -1))])

#Then train the model for iteration 6
model_rf.fit(x_train, y_train)

#Then apply the probability threshold

y_predict_rf = (model_rf.predict_proba(x_test)[:, 1] >= 0.53).astype(int)

#________________________________________________________________________________________________________________________
#Now can examine the resulting confusion matrix for iteration 6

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

tp, fp, fn, tn = show_confusion_matrix(y_test, y_predict_rf, title = "Iteration 6")

#________________________________________________________________________________________________________________________
#Lastly, include the ROC curve

from sklearn.metrics import RocCurveDisplay

disp = RocCurveDisplay.from_estimator(model_rf, x_test, y_test, pos_label = 1)
disp.line_.set_color("darkorange")

plt.plot([0, 1], [0, 1], color = "black")
plt.title("Iteration 6: ROC Curve")
plt.legend()
plt.grid(True)
plt.show()

#________________________________________________________________________________________________________________________
#Print the recall, precision, and F1 scores

print(f"Precision: {precision_score(y_test, y_predict_rf):.4f}")
print(f"Recall:    {recall_score(y_test, y_predict_rf):.4f}")
print(f"F1-Score:  {f1_score(y_test, y_predict_rf):.4f}")

