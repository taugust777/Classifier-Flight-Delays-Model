#The planes notebook demonstrated the EDA and iteration 1, where manual hyperparameters were chosen
#This notebook will run iteration 2 of the model
#In iteration 1, it was seen that the model predicted no delay a good amount of the time
#This was because the dataset was heavily skewed towards no-delay binary assignments
#In iteration 2, this will be accounted for by telling the model to assume that the two binary classes are balanced

#Make sure to load the required packages from the script: "Packages.py"

#Load in the data 
train_data = pd.read_csv("/share/ESCI446/Project_Datasets/Flight_Delays/train.csv", delimiter = ",")
test_data = pd.read_csv("/share/ESCI446/Project_Datasets/Flight_Delays/test.csv", delimiter = ",")

#_____________________________________________________________________________________________________________
#Then, once again, drop non-numeric values

numeric_train_data = train_data.drop(columns = ["CARRIER_NAME", "PREVIOUS_AIRPORT", "DEP_TIME_BLK", "DEPARTING_AIRPORT",])

#_____________________________________________________________________________________________________________
#Now define the training data and test data
x_values = numeric_train_data.drop(columns = ["DEP_DEL15"])
y_values = numeric_train_data["DEP_DEL15"]

x_train, x_test, y_train, y_test = train_test_split(x_values, y_values, test_size = 0.20, random_state = 7)

#_____________________________________________________________________________________________________________
#Keep the manually selected hyperparameters the same (max_depth = 4)
#But now tell the model to weigh the two classes evenly (class_weight = "balanced")
#This way it can't just guess no delay every time

model_tree = Pipeline(steps = [("tree", DecisionTreeClassifier(max_depth = 4, class_weight = "balanced"))])

#Then train it again
model_tree.fit(x_train, y_train)

#_____________________________________________________________________________________________________________
#Now print out the decision tree:

feature_names = list(x_train.columns.to_numpy())
text_tree = export_text(model_tree["tree"], feature_names = feature_names)
print(text_tree)

fig, ax = plt.subplots(figsize = (10, 8))

plot_tree(model_tree["tree"], feature_names = x_train.columns, class_names = ["No Delay", "Delay"], ax = ax, fontsize = 2)

y_predict_tree = model_tree.predict(x_test)

#_____________________________________________________________________________________________________________
#Now can examine the resulting confusion matrix for iteration 2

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

tp, fp, fn, tn = show_confusion_matrix(y_test, y_predict_tree, title = "Iteration 2")

#_____________________________________________________________________________________________________________
#Lastly, include the ROC curve

from sklearn.metrics import RocCurveDisplay

disp = RocCurveDisplay.from_estimator(model_tree, x_test, y_test, pos_label = 1)
disp.line_.set_color("darkorange")

plt.plot([0, 1], [0, 1], color = "black")
plt.title("Iteration 2: ROC Curve")
plt.legend()
plt.grid(True)
plt.show()

#_____________________________________________________________________________________________________________
#Print the recall, precision, and F1 scores

print(f"Precision: {precision_score(y_test, y_predict_tree):.4f}")
print(f"Recall:    {recall_score(y_test, y_predict_tree):.4f}")
print(f"F1-Score:  {f1_score(y_test, y_predict_tree):.4f}")
