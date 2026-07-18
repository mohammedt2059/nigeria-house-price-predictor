#!/usr/bin/env python
# coding: utf-8

# In[73]:


import pandas as pd

data = pd.read_csv("nigeria_houses_data.csv")



# In[74]:


data.describe()


# In[75]:


data.isnull().sum()


# In[76]:


data.info()


# In[77]:


data = data[data["price"] >= 1000000]


# In[78]:


data.sort_values("price", ascending = False).head(20)


# In[79]:


data = data[data["price"] <= 15000000000]


# In[80]:


data.describe()


# In[81]:


import matplotlib.pyplot as plt
import seaborn as sns

plt.figure(figsize = (5, 5))

plt.hist(data["price"], bins = 100)
plt.xlabel("Price")
plt.ylabel("Features")
plt.title("Price Distribution")

plt.show()


# In[82]:


data["title"].value_counts()


# In[83]:


data["state"].value_counts()


# In[84]:


data["town"].value_counts()


# In[85]:


data.groupby("state")["price"].mean().sort_values( ascending = False).head(10)


# In[86]:


data.groupby("town")["price"].mean().sort_values( ascending = False).head(10)


# In[15]:


data[data["price"]<1000000]


# In[16]:


Q1 = data["price"].quantile(0.25)
Q3 = data["price"].quantile(0.75)

IQR = Q3 - Q1 

lower_bound = Q1 - 1.5 * IQR
upper_bound = Q3 -1.5 * IQR

print("Lower Bound:", lower_bound)
print("Upper Bound:", upper_bound)


# In[17]:


outliers = data[(data["price"] < lower_bound) | (data["price"] > upper_bound)]

outliers.shape


# In[18]:


data[data["price"] > upper_bound].sort_values( "price", ascending = False ).head(10)


# In[19]:


data.corr(numeric_only = True)


# In[20]:


plt.figure(figsize = (10 , 5))

sns.heatmap(
    data.corr(numeric_only = True),
    annot = True,
    cmap = "coolwarm"
)

plt.title("Features Corelation")

plt.show()


# In[21]:


data["total_rooms"] = (
    data["bedrooms"]+
    data["bathrooms"]+
    data["toilets"]
)


# In[22]:


import numpy as np

data["luxury_property"] = np.where(
    data["bedrooms"] >= 6,
    1,
    0
)


# In[23]:


data.head()


# In[24]:


X = data.drop("price", axis = 1)
Y = data["price"]


# In[25]:


from sklearn.model_selection import train_test_split

X_train, X_test, Y_train, Y_test = train_test_split(
    X, Y,
    test_size = 0.2,
    random_state = 42
)


# In[26]:


X.dtypes


# In[27]:


numerical_features = [
    "bedrooms",
    "bathrooms",
    "toilets",
    "parking_space",
    "total_rooms",
    "luxury_property"
]

categorical_features = [
    "town",
    "state",
    "title"
]


# In[28]:


from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline


# In[29]:


preprocessor = ColumnTransformer(
    transformers = [
        (
            "cat",
            OneHotEncoder(
                handle_unknown = "ignore"
            ),
            categorical_features
        )
    ],
    remainder = "passthrough"
)


# In[30]:


X_train.shape, X_test.shape


# In[31]:


from sklearn.ensemble import GradientBoostingRegressor

model = Pipeline(
    steps = [
    ("preprocessor", preprocessor),
    ("model", GradientBoostingRegressor())
    ]
)


# In[32]:


model.fit(X_train, Y_train)


# In[33]:


y_pred = model.predict(X_test)


# In[34]:


from sklearn.metrics import mean_absolute_error, r2_score, mean_squared_error

gb_r2 = r2_score(Y_test, y_pred)
gb_mae = mean_absolute_error(Y_test, y_pred)
gb_rmse = np.sqrt(mean_squared_error(Y_test, y_pred))

print("R2 Score:", gb_r2)
print("MAE:", gb_mae)
print("RMSE:", gb_rmse)


# In[35]:


town_frequency = data["town"].value_counts()
data["town_frequency"] = data["town"].map(town_frequency)


# In[36]:


data[["town", "town_frequency"]].head()


# In[37]:


state_frequency = data["state"].value_counts()
data["state_frequency"] = data["state"].map(state_frequency)


# In[38]:


data[["state", "state_frequency"]].head()


# In[39]:


data["property_size_score"] = (
    data["bedrooms"] * 3 +
    data["bathrooms"] * 2 +
    data["toilets"]
)


# In[40]:


data.head()


# In[41]:


gb_model = Pipeline(
    steps = [
        ("preprocessor", preprocessor),
        ("model", GradientBoostingRegressor(
            n_estimators = [100, 200, 300],
            learning_rate = [0.01, 0.052, 0.03],
            max_depth = [2, 3, 4],
            random_state = 42
        ))
    ]
)


# In[42]:


gb_mae = mean_absolute_error(Y_test, y_pred)
gb_rmse = np.sqrt(mean_squared_error(Y_test, y_pred))
gb_r2 = r2_score(Y_test, y_pred)

print("MAE:", gb_mae)
print("RMSE:", gb_rmse)
print("R2:", gb_r2)


# In[43]:


from sklearn.ensemble import RandomForestRegressor

rf_model = Pipeline(
    steps = [
        ("preprocessor", preprocessor),
        ("model", RandomForestRegressor(random_state = 42))
    ]
)


# In[44]:


rf_model.fit(X_train, Y_train)


# In[45]:


rf_pred = rf_model.predict(X_test)


# In[46]:


rf_mae = mean_absolute_error(Y_test, rf_pred)
rf_rmse = np.sqrt(mean_squared_error(Y_test, rf_pred))
rf_r2 = r2_score(Y_test, rf_pred)

print("MAE:", rf_mae)
print("RMSE:", rf_rmse)
print("R2:", rf_r2)


# In[47]:


from sklearn.linear_model import LinearRegression

linear_model = Pipeline(
    steps = [
        ("preprocessor", preprocessor),
        ("model", LinearRegression())
    ]
)


# In[48]:


linear_model.fit(X_train, Y_train)


# In[49]:


linear_pred = linear_model.predict(X_test)


# In[50]:


linear_mae = mean_absolute_error(Y_test, linear_pred)
linear_rmse = np.sqrt(mean_squared_error(Y_test, linear_pred))
linear_r2 = r2_score(Y_test, linear_pred)

print("MAE:", linear_mae)
print("RMSE:", linear_rmse)
print("R2:", linear_r2)


# In[51]:


print(Y_train.max())
print(Y_test.max())


# In[52]:


data["price"].describe()


# In[53]:


data.columns


# In[54]:


y_pred[:10]


# In[55]:


pd.DataFrame({
    "Actual": Y_test.values[:10],
    "Predicted": y_pred[:10]
})


# In[56]:


print("Actual max:", Y_test.max())
print("Predicted max:", y_pred.max())



# In[59]:


from sklearn.model_selection import GridSearchCV

param_grid ={
    "model__n_estimators": [100, 200, 300],
    "model__learning_rate": [0.01, 0.02, 0.03],
    "model__max_depth": [2, 3, 4]
}

grid_search = GridSearchCV(
    estimator = model,
    param_grid = param_grid,
    cv = 5,
    scoring = "r2",
    n_jobs = -1
)


# In[60]:


grid_search.fit(X_train, Y_train)


# In[61]:


best_model = grid_search.best_estimator_


# In[62]:


best_pred = best_model.predict(X_test)


# In[64]:


print("R2:", r2_score(Y_test, best_pred))
print("MAE:", mean_absolute_error(Y_test, best_pred))
print("RMSE:", np.sqrt(mean_squared_error(Y_test, best_pred)))


# In[65]:


import joblib

joblib.dump(best_model, "nigeria_house_price_model.pkl")


# In[66]:


loaded_model = joblib.load("nigeria_house_price_model.pkl")


# In[70]:


import streamlit as st


# In[72]:


st.set_page_config(
    page_title = "Nigerian House Price Predictor",
    page_icon = "House",
    layout = "centered"
)

st.title("Nigerian House Price Predictor")

st.write(
    "Enter the house details below to estimate its market price."
)


# In[88]:


bedrooms = st.number_input(
    "Number pf Bedrooms",
    min_value = 1,
    max_value = 9,
    value = 4
)

bathrooms = st.number_input(
    "Number of Bathrooms",
    min_value = 1,
    max_value = 9,
    value= 5
)

toilets = st.number_input(
    "Number of Toilets",
    min_value = 1,
    max_value = 9,
    value = 5
)

parking_space = st.number_input(
    "Parking Spaces",
    min_value = 1,
    max_value = 9,
    value = 4
)

title = st.selectbox(
    "Property Type",
    [
        "Detached Duplex",
        "Terraced Duplexes",
        "Semi Detached Duplex",
        "Detached Bungalow",
        "Block of Flats",
        "Semi Detached Bungalow",
        "Terraced Bungalow"
    ]
)

town = st.text_input(
    "Town",
    "Lekki"
)

state = st.selectbox(
    "State",
    [
          "Lagos",
        "Abuja",
        "Ogun",
        "Rivers",
        "Oyo",
        "Enugu"
    ]
)


# In[89]:


if st.button("Predict House Price"):
    st.write("Prediction button clicked")


# In[ ]:




