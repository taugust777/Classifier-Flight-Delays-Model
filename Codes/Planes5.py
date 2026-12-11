#Iteration 4 examined the effect of shifting the class weight parameter slightly beyond 0.5
#Results showed a very slight improvement in the F1 score, while ROC remained the same
#Iteration 5 will apply random forest averaging 100 trees together

#Make sure to load the required packages from the script: "Packages.py"

#Load in the data again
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
#Now, from iteration 3, the best hyperparameters were max_depth = 18 and min_samples_leaf = 200

#So apply those as well as the random forest with 100 trees
model_rf = Pipeline(steps = [("rf", RandomForestClassifier(n_estimators = 100, max_depth = 18,
                                                                                   min_samples_leaf = 200, 
                                                                                   class_weight = "balanced", 
                                                                                   n_jobs = -1))])

#Then train the model for iteration 5
model_rf.fit(x_train, y_train)

#Then apply the probability threshold

y_predict_rf = (model_rf.predict_proba(x_test)[:, 1] >= 0.53).astype(int)

#________________________________________________________________________________________________________________________
#Now can examine the resulting confusion matrix for iteration 5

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

tp, fp, fn, tn = show_confusion_matrix(y_test, y_predict_rf, title = "Iteration 5")

#________________________________________________________________________________________________________________________
#Lastly, include the ROC curve

from sklearn.metrics import RocCurveDisplay

disp = RocCurveDisplay.from_estimator(model_rf, x_test, y_test, pos_label = 1)
disp.line_.set_color("darkorange")

plt.plot([0, 1], [0, 1], color = "black")
plt.title("Iteration 5: ROC Curve")
plt.legend()
plt.grid(True)
plt.show()

#________________________________________________________________________________________________________________________
#Print the recall, precision, and F1 scores

print(f"Precision: {precision_score(y_test, y_predict_rf):.4f}")
print(f"Recall:    {recall_score(y_test, y_predict_rf):.4f}")
print(f"F1-Score:  {f1_score(y_test, y_predict_rf):.4f}")
