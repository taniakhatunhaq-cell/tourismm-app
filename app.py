import os
import glob
import streamlit as st
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(page_title="Tourism Experience Analytics", layout="wide")
st.title("Tourism Experience Analytics")

features = ["VisitYear", "VisitMonth", "ContinentId", "RegionId", "CountryId", "AttractionId", "AttractionTypeId"]

@st.cache_data
def load_data():
    base = os.path.dirname(os.path.abspath(__file__))
    found = sorted(glob.glob(os.path.join(base, "clean_tourism*")))
    if not found:
        raise FileNotFoundError("No file starting with clean_tourism was found in the repository")
    path = found[0]
    with open(path, "rb") as f:
        start = f.read(2)
    if start == b"PK":
        return pd.read_excel(path)
    return pd.read_csv(path)

@st.cache_resource
def train_model():
    data = load_data()
    model = RandomForestClassifier(n_estimators=60, min_samples_leaf=5, random_state=42, n_jobs=-1)
    model.fit(data[features], data["VisitModeName"])
    return model

@st.cache_resource
def build_similarity():
    data = load_data()
    matrix = data.pivot_table(index="UserId", columns="Attraction", values="Rating", aggfunc="mean").fillna(0)
    return pd.DataFrame(cosine_similarity(matrix.T), index=matrix.columns, columns=matrix.columns)

df = load_data()
model = train_model()
sim = build_similarity()

tab1, tab2, tab3 = st.tabs(["Predict visit mode", "Recommend places", "Insights"])

with tab1:
    st.subheader("How will this tourist travel?")
    country = st.selectbox("Your country", sorted(df["Country"].dropna().unique()))
    month = st.selectbox("Month of visit", list(range(1, 13)))
    attraction = st.selectbox("Attraction you want to visit", sorted(df["Attraction"].dropna().unique()))
    if st.button("Predict visit mode"):
        c = df[df["Country"] == country].iloc[0]
        a = df[df["Attraction"] == attraction].iloc[0]
        row = pd.DataFrame([{
            "VisitYear": int(df["VisitYear"].max()),
            "VisitMonth": month,
            "ContinentId": c["ContinentId"],
            "RegionId": c["RegionId"],
            "CountryId": c["CountryId"],
            "AttractionId": a["AttractionId"],
            "AttractionTypeId": a["AttractionTypeId"],
        }])
        chances = pd.Series(model.predict_proba(row)[0], index=model.classes_).sort_values(ascending=False)
        st.success("Most likely visit mode: " + chances.index[0])
        st.bar_chart(chances)

with tab2:
    st.subheader("Places you may like")
    liked = st.multiselect("Select places you liked before", sorted(df["Attraction"].dropna().unique()))
    if st.button("Recommend"):
        if liked:
            scores = sim[liked].sum(axis=1).drop(liked).sort_values(ascending=False).head(5)
            st.write("Top 5 suggestions for you:")
            st.table(scores.rename("Score"))
        else:
            st.write("Most popular places right now:")
            st.table(df["Attraction"].value_counts().head(5).rename("Visits"))

with tab3:
    st.subheader("Popular attractions")
    st.bar_chart(df["Attraction"].value_counts().head(10))
    st.subheader("Top countries of tourists")
    st.bar_chart(df["Country"].value_counts().head(10))
    st.subheader("Visit modes (user segments)")
    st.bar_chart(df["VisitModeName"].value_counts())
