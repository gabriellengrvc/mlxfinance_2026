# -*- coding: utf-8 -*-
"""Gabrielle Gervacio - FundHer Capital - KWK Goldman Sachs Bloomberg ML x Finance Challenge - Final Project.ipynb
---
## 1. Research question (REQUIRED)
Investors are pouring more money into venture capital and startups than ever before. In 2024, $289 billion was put into global venture capital, yet all-female teams only received 2.3% of global venture capital (Pitchfork, 2024), a much smaller share than their male counterparts. Do female-founded startups raise different amounts of venture capital than comparable male-founded startups when controlling for industry, funding stage, geography, and year? And how can ML identify gender-based disparities in venture capital funding to help investors make more equitable decisions?

**What I'm predicting (target variable):**

Funding amount in USD

**Is this a classification problem (predicting a category) or a regression problem (predicting a number)?**

Regression

---
## 2. Dataset (REQUIRED)

Instructions: Fill in the table. If you used more than one dataset, add a row for each.

| Dataset name | Link / source | # of rows | Why I chose it |
|---|---|---|---|
| Crunchbase 2013 Snapshot dataset | https://www.kaggle.com/datasets/justinas/startup-investments | 11 csv files, 1500237 rows total| It contains startup activity from 1990 to December 2013 including 196K companies, 175 countries, and 52K funding rounds, the most complete free available online dataset (up to date data from Crunchbase is paywalled)  |
||Google drive link to csv files: https://drive.google.com/drive/folders/15BO_6dwriBz6_c-eFDbJsZMHjAstGo_J?usp=sharing
"""

# Commented out IPython magic to ensure Python compatibility.
# %pip install pandas numpy gender-guesser

import pandas as pd
import numpy as np
import unicodedata
import requests
import os
import re
import gender_guesser.detector as gender
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from google.colab import drive
drive.mount('/content/drive')

# Taking only the csv files relevant for our analysis
objects = pd.read_csv("/content/drive/MyDrive/MLxFinance/objects.csv", low_memory=False)
people = pd.read_csv("/content/drive/MyDrive/MLxFinance/people.csv", low_memory=False)
relationships = pd.read_csv("/content/drive/MyDrive/MLxFinance/relationships.csv", low_memory=False)
funding_rounds = pd.read_csv("/content/drive/MyDrive/MLxFinance/funding_rounds.csv", low_memory=False)
offices = pd.read_csv("/content/drive/MyDrive/MLxFinance/offices.csv", low_memory=False)
degrees = pd.read_csv("/content/drive/MyDrive/MLxFinance/degrees.csv", low_memory=False)

objects.head()

people.head()

relationships.head()

funding_rounds.head()

offices.head()

degrees.head()

"""---
## 3. Data cleaning (REQUIRED)

**Instructions:** Clean your data in the code cell below (for example: fill or drop missing values, drop columns you don't need, convert text categories to numbers). Then list what you changed and why.

1. I dropped dropped duplicates, filled missing codes with the string "unknown" to keep everything clean.

2. I only kept columns that were relevant to our research question.

3. I only kept companies that reported raised funding amount and dropped companies that did not since our target is the funding amount.

4. I added a founder's gender, founding team gender (all_male, all_female, mixed), and number of founders per company columns with gender-guesser and genderize.io since the dataset did not have a gender column. I dropped founders and teams with "unknown" gender labeled.

5. I added columns on the educational background of the founders as a feature since I thought that it would be an interesting factor to take into account for our model.

5. I took the natural logarithm of the target variable raised_amount_usd to compress the large values and spread out small values making the patterns between variables clearer and predictions more stable and reliable.

6. I fixed the data types to the correct format, converted categorical variables into binary indicator columns in order to prepare them for the ML models.
"""

# Check for missing values and data types first
datasets = { "Objects": objects, "People": people, "Relationships": relationships, "Funding rounds": funding_rounds, "Offices": offices, "Degrees": degrees }

for name, table in datasets.items():
    print(f"{name.upper()}")
    print("Dimensions:", table.shape)
    print("Duplicate Rows:", table.duplicated().sum())
    summary = pd.DataFrame({
        "Data Type": table.dtypes,
        "Missing Values": table.isnull().sum(),
        "Missing (%)": (table.isnull().mean() * 100).round(2),
        "Unique Values": table.nunique()
    })
    display(summary)

# Only keeping relevant columns, dropping ones that are irrelevant or with too many missing values
objects = objects[["id", "entity_type", "category_code", "country_code", "state_code", "founded_at"]].copy()
people = people[["object_id", "first_name", "last_name"]].copy()
relationships = relationships[["person_object_id", "relationship_object_id", "title"]].copy()
funding_rounds = funding_rounds[["funding_round_id", "object_id", "funded_at", "funding_round_type","is_first_round", "raised_amount_usd"]].copy()
degrees = degrees[["object_id", "degree_type", "institution", "subject"]].copy()
offices = offices[["object_id", "latitude", "longitude"]].copy()

# Fill missing values with unknown
objects[["category_code", "country_code"]] = objects[["category_code", "country_code"]].fillna("unknown")

# Only keep companies that had a funding round/raised money
companies = objects[(objects["entity_type"] == "Company") & (objects["id"].isin(funding_rounds["object_id"]))].copy()

# Clean and format first names
def clean_names(name):
    if not isinstance(name, str):
        return None

    # Normalize unicode to remove accents (e.g.'Clément')
    nfkd = unicodedata.normalize("NFKD", name)
    clean_name = "".join(c for c in nfkd if not unicodedata.combining(c))

    # Lowercase and removing any non-letter symbols
    names = clean_name.lower().replace(".", " ").replace("-", " ").split()
    names = [re.sub(r"[^a-z]", "", n) for n in names]

    # Filter out titles
    titles = {"dr", "mr", "mrs", "ms", "prof"}
    valid_names = [n for n in names if len(n) > 1 and n not in titles]
    return valid_names[0] if valid_names else None

# Identify company founders in the relationships.csv
founders = relationships[
    relationships["title"].str.contains("founder", case=False, na=False) &
    relationships["relationship_object_id"].str.startswith("c:", na=False)].copy()

# Merge people to founders, matching founder to first name, drop duplicates and apply clean_names function
founders = founders.merge(people, left_on="person_object_id", right_on="object_id", how="left").drop_duplicates(subset=["person_object_id", "relationship_object_id"])
founders["name"] = founders["first_name"].apply(clean_names)

# Use gender-guesser to predict gender from cleaned first names
detector = gender.Detector(case_sensitive=False)

def guess_gender(name):
    if not isinstance(name, str):
        return "unknown"
    g = detector.get_gender(name)
    if g in ("male", "mostly_male"):
        return "male"
    if g in ("female", "mostly_female"):
        return "female"
    return "unknown"

founders["gender"] = founders["name"].apply(guess_gender)

# Print unknown percentage and count
percentage_unknown = (founders["gender"] == "unknown").mean() * 100
print(f"{percentage_unknown:.1f}% unknown genders (after gender-guesser)")
print(f"{(founders['gender'] == 'unknown').sum()} founders with unknown genders")

no_founders = funding_rounds[~funding_rounds["object_id"].isin(founders["relationship_object_id"])]
print(f"{len(no_founders)} rounds with no founder information")

# Call genderize.io api to classify the remaining unknown founder gender names with ≥90% probability
from google.colab import userdata
KEY = userdata.get("GENDERIZE_KEY")

# Founders with unclassifiable/unisex names are categorized as "unknown"
CACHE = "/content/drive/MyDrive/MLxFinance/genderize_results.csv"
if os.path.exists(CACHE): # If already ran genderize.io then use output from the last run
    check = pd.read_csv(CACHE)
else:
    top = founders.loc[founders["gender"] == "unknown", "name"].value_counts().head(1000).index
    rows = []
    for i in range(0, len(top), 10):
        r = requests.get("https://api.genderize.io", params=[("name[]", n) for n in top[i:i + 10]] + [("apikey", KEY)] )
        if r.status_code != 200:
            print("Stopped at batch", i // 10, "- status", r.status_code)
            break
        rows += r.json()
    check = pd.DataFrame(rows)
    check.to_csv(CACHE, index=False)

sure = check[(check["probability"] >= 0.9) & (check["count"] >= 10)]
lookup = dict(zip(sure["name"], sure["gender"]))
unknown = founders["gender"] == "unknown"
founders.loc[unknown, "gender"] = founders.loc[unknown, "name"].map(lookup).fillna("unknown")
print(round((founders["gender"] == "unknown").mean() * 100, 1), "% unknown (after genderize.io)")

# We categorize each founding team to all-female, all-male, or mixed
company_gender = pd.crosstab(founders["relationship_object_id"], founders["gender"])
company_gender = company_gender.reindex(columns=["female", "male", "unknown"], fill_value=0)
conditions = [
    (company_gender["female"] > 0) & (company_gender["male"] == 0) & (company_gender["unknown"] == 0), # All-female = females, no males, no unknowns
    (company_gender["male"] > 0) & (company_gender["female"] == 0) & (company_gender["unknown"] == 0), # All-male = males, no females, no unknowns
    (company_gender["female"] > 0) & (company_gender["male"] > 0) # Mixed = at least one female and at least one male
]
choices = ["all_female", "all_male", "mixed"]

# Everything else is 'unknown'
company_gender["team_gender"] = np.select(conditions, choices, default="unknown")
company_gender = company_gender.reset_index().rename(columns={"relationship_object_id": "company_id"})

# Add number of founders in the founding team as a feature
company_gender["n_founders"] = company_gender[["female", "male", "unknown"]].sum(axis=1)

# Merging company_gender to funding_rounds
df = funding_rounds.merge(company_gender, left_on="object_id", right_on="company_id", how="inner")

company_info = objects[objects["entity_type"] == "Company"].drop(columns="entity_type")
df = df.merge(company_info, left_on="object_id", right_on="id", how="left")
df = df.drop(columns=["company_id", "id"])

# Standardize degree text fields
for col in ["degree_type", "institution", "subject"]:
    degrees[col + "_clean"] = degrees[col].fillna("").str.strip().str.lower()

# We check for PhDs, Doctorates, or MBAs
degrees["has_phd"] = degrees["degree_type_clean"].str.contains(r"\bph\.?d\b|doctorate|\bd\.?phil\b", regex=True).astype(int)
degrees["has_mba"] = degrees["degree_type_clean"].str.contains(r"\bm\.?b\.?a\b", regex=True).astype(int)

# Group top ranked universities
top_ranked_uni_names = [
    r"\bharvard", r"\bstanford", r"\bmit\b|massachusetts institute of technology",
    r"\byale\b", r"uc berkeley|university of california.{0,3}berkeley", r"\bprinceton",
    r"columbia university", r"\bcornell", r"brown university", r"\bdartmouth",
    r"university of pennsylvania|\bwharton|\bupenn", r"\bcaltech|california institute of technology",
    r"university of chicago", r"carnegie mellon|\bcmu\b",
    r"university of oxford|oxford university", r"university of cambridge|cambridge university",
    r"\beth\b|eth zurich|\bepfl\b|imperial college|tsinghua|peking university",
    r"\biit\b|indian institute of technology|national university of singapore|insead"
]

degrees["top_ranked_school"] = degrees["institution_clean"].str.contains("|".join(top_ranked_uni_names), regex=True).astype(int)

# Group degree disciplines (Technical, Business, and Sciences)
degrees["is_technical"] = degrees["subject_clean"].str.contains( r"comput|engineer|software|informatics|math|physics|statistic|data|electr|robot", regex=True).astype(int)
degrees["is_business"] = degrees["subject_clean"].str.contains(r"business|financ|econom|management|accounting|marketing", regex=True).astype(int)
degrees["is_science"] = degrees["subject_clean"].str.contains(r"biolog|chem|medic|pharm|neuro|biotech|life science", regex=True).astype(int)
education_features = ["has_phd", "has_mba", "top_ranked_school", "is_technical", "is_business", "is_science"]

# Person/founder education level
person_education = (
    degrees.groupby("object_id")
    .agg(**{f: (f, "max") for f in education_features}, degree_count=("degree_type", "count"))
    .reset_index()
    .rename(columns={"object_id": "person_object_id"})
)

founder_ed = founders.merge(person_education, on="person_object_id", how="left")
founder_ed["has_degree_data"] = founder_ed["degree_count"].notna().astype(int)
founder_ed[education_features] = founder_ed[education_features].fillna(0).astype(int)

# Company level
company_education = (
    founder_ed.groupby("relationship_object_id")[education_features + ["has_degree_data"]]
    .max()
    .reset_index()
    .rename(columns={"relationship_object_id": "object_id"})
)

# Merge into the primary modeling dataset
df = df.merge(company_education, on="object_id", how="left")
df[education_features + ["has_degree_data"]] = df[education_features + ["has_degree_data"]].fillna(0).astype(int)

# Filter offices with valid headquarter location coordinates and drop duplicates
clean_offices = (
    offices.dropna(subset=["latitude", "longitude"])
    .query("latitude != 0 or longitude != 0")
    .drop_duplicates(subset=["object_id"])
)

# Merge and sort offices by team gender
map_df = df.merge(clean_offices[["object_id", "latitude", "longitude"]], on="object_id", how="inner")

# Filter out companies with unknown team genders and companies with zero funding
map_df_clean = map_df[(map_df["team_gender"] != "unknown") & (map_df["raised_amount_usd"] > 0)].copy()

# Sort for team_gender
map_df_sorted = map_df_clean.assign( team_gender=pd.Categorical(map_df_clean["team_gender"], categories=["all_male", "mixed", "all_female"])).sort_values("team_gender")

# Make funded year the right format, remove unusable rows
df["funded_year"] = pd.to_datetime(df["funded_at"], errors="coerce").dt.year
df = df.dropna(subset=["funded_year"]).copy()
df["funded_year"] = df["funded_year"].astype(int)

# Using log of the amount to round sizes
df = df[df["raised_amount_usd"] > 0].copy()
df["log_raised"] = np.log(df["raised_amount_usd"])

# Convert true/false to 1/0
df["is_first_round"] = df["is_first_round"].astype(int)

#Drop unknown gender teams
df = df[df["team_gender"] != "unknown"].copy()

# Fill missing category_code and country_code as unknown
df["category_code"] = df["category_code"].fillna("unknown")
df["country_code"] = df["country_code"].fillna("unknown")

# Make all_male the reference group
df["team_gender"] = pd.Categorical(df["team_gender"], categories=["all_male", "all_female", "mixed"])

# Text categories to 0/1
features = ["team_gender", "funding_round_type", "category_code", "country_code",
            "funded_year", "is_first_round", "n_founders",
            "has_phd", "has_mba", "top_ranked_school",
            "is_technical", "is_business", "is_science", "has_degree_data"]
X = pd.get_dummies(df[features], # one-hot encoding
                   columns=["team_gender", "funding_round_type", "category_code", "country_code"],
                   drop_first=True, dtype=int) # We drop_first since all_male is the reference group
y = df["log_raised"]

print(X.shape)
print(X.columns[:142].tolist())

"""---
## 4. Exploring the data (REQUIRED)

**Instructions:** Include at least one chart from your EDA (you can reuse your Checkpoint 3 work). Under it, write 1-2 sentences about what it shows.

### Summary
Our final cleaned dataset, containing only teams with known gender compositions, valid funding amounts, and recorded funding years, consists of 19,053 funding rounds spanning from 1960 to 2013.

* Primary Target Variable: raised_amount_usd
* Average Funding Round: 8.58M USD
* Median Funding Round: 2.00M USD
* Demographic Breakdown:
  * **All-Male Teams:** 86.35% of rounds
  * **Mixed Teams:** 9.20% of rounds
  * **All-Female Teams:** 4.46% of rounds
"""

summary = df.groupby("team_gender", observed=True).agg(
    rounds=("raised_amount_usd", "size"),
    median_musd=("raised_amount_usd", lambda s: s.median() / 1e6),
    mean_musd=("raised_amount_usd", lambda s: s.mean() / 1e6),
).reindex(["all_male", "all_female", "mixed"])
summary["share_of_rounds_%"] = summary["rounds"] / summary["rounds"].sum() * 100
display(summary.round(2))

print("Funding rounds:", len(df), "| companies:", df["object_id"].nunique())
print("Years:", int(df["funded_year"].min()), "to", int(df["funded_year"].max()))
print("\nRound size (USD millions):")
print((df["raised_amount_usd"] / 1e6).describe().round(2))

"""Our data is skewed, the average is easily inflated by some of the outlier startups that raised massive $100M+ rounds. Therefore, the median gives a more accurate depiction the typical startup funding."""

# Distribution charts

linear_data = df["raised_amount_usd"] / 1e6
log_data = np.log(df["raised_amount_usd"].dropna())

fig = make_subplots(
    rows=1, cols=2,
    horizontal_spacing=0.12,
    subplot_titles=(
        "Distribution of Raw Funding Round Sizes",
        "Log-Transformed Round Size (Target Variable)"
    )
)

fig.add_trace(
    go.Histogram(
        x=linear_data,
        nbinsx=60,
        marker_color="#743f9d",
        marker_line_color="#111111",
        marker_line_width=1
    ),
    row=1, col=1
)

fig.add_trace(
    go.Histogram(
        x=log_data,
        nbinsx=60,
        marker_color="#743f9d",
        marker_line_color="#111111",
        marker_line_width=1
    ),
    row=1, col=2
)

fig.update_xaxes(title_text="Round Sizes in USD Millions", row=1, col=1, gridcolor="#262626", zeroline=False)
fig.update_yaxes(title_text="Number of rounds", row=1, col=1, gridcolor="#262626", zeroline=False)

fig.update_xaxes(title_text="log(USD)", row=1, col=2, gridcolor="#262626", zeroline=False)
fig.update_yaxes(title_text="Number of rounds", row=1, col=2, gridcolor="#262626", zeroline=False)

fig.update_layout(
    paper_bgcolor="#111111",
    plot_bgcolor="#161616",
    font=dict(color="#e8e8e8", family="Helvetica, Arial"),
    height=500,
    showlegend=False,
    margin=dict(l=60, r=40, t=80, b=60),
    title=dict(
        text="Target Variable Analysis: Raised Amount USD",
        x=0.02,
        font=dict(size=18),
    )
)

fig.update_annotations(font=dict(color="#e8e8e8", size=13))
fig.show()

"""### Distribution charts

* The linear distribution chart shows extreme right skewness of the data because a small percentage of deals raise hundreds of millions or billions of dollars while the majority of startups do not.
* By taking the natural logarithm, it looks more normal shaped to help normalize the variance of our residuals. I will therefore use the log-transformation values for our models.
"""

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

stages_to_keep = ["angel", "series-a", "series-b", "series-c+"]
stage_data = df[df["funding_round_type"].isin(stages_to_keep)]


def calculate_medians(data, group_by_col):
  grouped = data.groupby([group_by_col, "team_gender"], observed=True)[
      "raised_amount_usd"
  ]
  summary = grouped.agg(
      median_musd=lambda x: x.median() / 1e6, total_rounds="size"
  ).reset_index()
  return summary


stage_medians = calculate_medians(stage_data, "funding_round_type")

# Calculate percentage gap vs. all_male
pivot_stages = stage_medians.pivot(
    index="funding_round_type", columns="team_gender", values="median_musd"
)
pivot_stages["mixed_gap_pct"] = (
    (pivot_stages["mixed"] - pivot_stages["all_male"])
    / pivot_stages["all_male"]
) * 100
pivot_stages["female_gap_pct"] = (
    (pivot_stages["all_female"] - pivot_stages["all_male"])
    / pivot_stages["all_male"]
) * 100
pivot_stages = pivot_stages.reset_index()

fig = make_subplots(rows=1, cols=1)

team_styles = {
    "all_male": {"name": "All-Male Team", "color": "#3c3b7d"},
    "mixed": {"name": "Mixed Team", "color": "#635d82"},
    "all_female": {"name": "All-Female Team", "color": "#743f9d"},
}

# Funding stage percentage gap (All-Female)
fig.add_trace(
    go.Scatter(
        x=pivot_stages["funding_round_type"],
        y=pivot_stages["female_gap_pct"],
        mode="lines+markers",
        name=team_styles["all_female"]["name"],
        line=dict(color=team_styles["all_female"]["color"], width=3.5),
        marker=dict(size=9, color=team_styles["all_female"]["color"]),
        hovertemplate="<b>All-Female vs All-Male</b><br>%{x}: %{y:+.1f}%<extra></extra>",
    )
)

# Funding stage percentage gap (Mixed)
fig.add_trace(
    go.Scatter(
        x=pivot_stages["funding_round_type"],
        y=pivot_stages["mixed_gap_pct"],
        mode="lines+markers",
        name=team_styles["mixed"]["name"],
        line=dict(color=team_styles["mixed"]["color"], width=3.5),
        marker=dict(size=9, color=team_styles["mixed"]["color"]),
        hovertemplate="<b>Mixed vs All-Male</b><br>%{x}: %{y:+.1f}%<extra></extra>",
    )
)

# Parity baseline line
fig.add_hline(
    y=0,
    line_dash="dash",
    line_color="#555555",
    annotation_text="Parity (0%)",
    annotation_position="bottom right",
    annotation_font=dict(color="#888888", size=11),
)

fig.update_xaxes(
    title_text="Funding Stage",
    gridcolor="#262626",
    zeroline=False,
    categoryorder="array",
    categoryarray=stages_to_keep,
)
fig.update_yaxes(
    title_text="Difference vs. All-Male Teams (%)",
    gridcolor="#262626",
    zeroline=False,
    ticksuffix="%",
)

fig.update_layout(
    paper_bgcolor="#111111",
    plot_bgcolor="#161616",
    font=dict(color="#e8e8e8", family="Helvetica, Arial"),
    width=700,
    height=550,
    margin=dict(l=80, r=40, t=100, b=60),
    title=dict(
        text=(
            "Funding Gap vs. All-Male Teams by Stage"
        ),
        x=0.03,
        font=dict(size=20),
    ),
    legend=dict(
        title="Team Composition",
        yanchor="top",
        y=0.98,
        xanchor="left",
        x=0.02,
        bgcolor="rgba(17,17,17,0.85)",
        bordercolor="#333333",
        borderwidth=1,
    ),
)

fig.show()

"""### Funding Gap per Funding Stage Chart

* All-female and mixed teams face the widest gap at the early funding stages but those who make it to later stagers start to raise more. Mixed-gender teams even outperform all-male teams at series-B funding stage.
* This tells us that the funding gap is dynamic and non-linear. I will therefore add interaction terms (Team_Gender × Funding_Stage) for our model.

"""

# Geographical Distribution Scatter Map

valid_funding = map_df_sorted["raised_amount_usd"].fillna(0)
sq_funding = np.sqrt(valid_funding) # Scale funding using square root to better visualize the size of funding
min_f, max_f = sq_funding.min(), sq_funding.max()
map_df_sorted["size_norm"] = (sq_funding - min_f) / (max_f - min_f) # scaling size of each circle increase proportional to funding

fig = px.scatter_geo(
    map_df_sorted,
    lat="latitude",
    lon="longitude",
    color="team_gender",
    size="size_norm",
    size_max=32,
    color_discrete_map={
        "all_male": "#3c3b7d",
        "mixed": "#635d82",
        "all_female": "#743f9d",
    },
    opacity=0.7,
    hover_name=(
        "company_name" if "company_name" in map_df_sorted.columns else None
    ),
    hover_data={ # Interactive hover
        "latitude": False,
        "longitude": False,
        "size_norm": False,
        "raised_amount_usd": ":$,.0f",
    },
    labels={
        "team_gender": "Team Composition",
        "raised_amount_usd": "Raised USD",
    },
)

fig.update_traces(marker=dict(line=dict(width=0)))

fig.update_geos(
    projection_type="natural earth", # natural earth map projection
    showframe=False,
    showcoastlines=False,
    showland=True,
    landcolor="#000000",
    showcountries=True,
    countrycolor="#3d3d3d",
    showocean=False,
    showlakes=False,
    bgcolor="#111111",
    lataxis_range=[-58, 85],
)

fig.update_layout(
    paper_bgcolor="#111111",
    font=dict(color="#e8e8e8", family="Helvetica, Arial"),
    margin=dict(l=10, r=10, t=90, b=10),
    height=560,
    title=dict(
        text=(
            "Global distribution of venture-backed startups by founder gender"
            " composition"
        ),
        x=0.02,
        font=dict(size=20),
    ),
    legend=dict(
        title="Team Composition",
        yanchor="top",
        y=0.99,
        xanchor="left",
        x=0.01,
        bgcolor="rgba(17,17,17,0.8)",
    )
)

fig.show()

"""### Global Geographic Distribution Scatter Map

* This map shows the clusters of venture activity which are mostly highly concentrated in Western countries.
* The quantity and sizes of the circles on the map help visualize the quantity of all-male teams across the world vs all-female teams and mixed teams.
"""

# Gaps
known_teams = company_gender.loc[company_gender["team_gender"] != "unknown", "company_id"]
has_founders = funding_rounds["object_id"].isin(company_gender["company_id"])
has_gender = funding_rounds["object_id"].isin(known_teams)
has_amount = funding_rounds["raised_amount_usd"] > 0
funnel = pd.Series({
    "All funding rounds": len(funding_rounds),
    "Has company has founders listed": has_founders.sum(),
    "Has team gender known": (has_founders & has_gender).sum(),
    "Has funding raised amount": (has_founders & has_gender & has_amount).sum(),
    "Final modelling table": len(df),
})
display(funnel.to_frame("rounds"))

# Top 10 names classified as unknown
display(founders.loc[founders["gender"] == "unknown", "name"].value_counts().head(10).to_frame("count"))

# Concentration on country
print(round((df["country_code"] == "USA").mean() * 100, 1), "% of rounds are in the USA")

# Funded years rounds count
display(df["funded_year"].value_counts().sort_index().to_frame("rounds").T)

# Outliers
display(df.nlargest(5, "raised_amount_usd")[["object_id", "funding_round_type", "raised_amount_usd", "team_gender", "funded_year"]])

# Small samples, rounds per stage and team
display(pd.crosstab(df["funding_round_type"], df["team_gender"], margins=True))

"""### Gaps & Red Flags

* Out of 52,928 total funding rounds in the dataset, only 24,589 (46.5%) have their founders listed.
* After applying gender classification, I was able to get a clean binary male/female classification for over 91% of individual founders. But after grouping the individual founders to founding teams, I dropped teams with founders with unknown gender which reduced the clean team gender sample even further. I decided to accept a smaller dataset of 19,053 to make sure each team in the data was correctly labeled, reliable and robust.
* The unknown names tend to be non-Western as there are more unisex international names, "tal", "krishna", "puneet", "han", etc.
* 76.3% of all rounds are located in the US. The model will be trained and tested on Western focused data.
* Most of our data is concentrated from 2005 - 2013 with very little data from 1960-2004. Light regression will be highly sensitive to extreme values.
* Early-stage rounds have higher sample sizes vs later growth-stage, this might make the regression predictions on outliers a little unstable.

---
## 5. Train/test split and baseline (REQUIRED)
A **baseline** is the simplest possible guess. If your model can't beat it, the model isn't adding much. Run the cell below as-is after filling in your features and target.
- For **classification**, the baseline always predicts the most common category.
- For **regression**, the baseline always predicts the average.
"""

from sklearn.model_selection import GroupShuffleSplit
from sklearn.dummy import DummyRegressor
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error

# The feature columns and target
features = ["team_gender", "funding_round_type", "category_code", "country_code",
            "funded_year", "is_first_round", "n_founders",
            "has_phd", "has_mba", "top_ranked_school",
            "is_technical", "is_business", "is_science", "has_degree_data"]
target = "log_raised"

X = pd.get_dummies(df[features], columns=["team_gender", "funding_round_type", "category_code", "country_code"], drop_first=True, dtype=int) # We drop first since all_male is the reference group
y = df[target]
groups = df["object_id"]

# Grouped split (to make sure all funding rounds for Company A go entirely into either training or testing preventing data leakage)
gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42) # 20% testing 80% training
train_idx, test_idx = next(gss.split(X, y, groups=groups)) # make sure that all rows sharing the same group ID are placed together
X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
groups_train = groups.iloc[train_idx]

# Regression baseline:
baseline = DummyRegressor(strategy="mean")
baseline.fit(X_train, y_train)
baseline_pred = baseline.predict(X_test)

# Calculate metrics
rmse_log = np.sqrt(mean_squared_error(y_test, baseline_pred))
r2_baseline = r2_score(y_test, baseline_pred)
baseline_pred_real = np.expm1(baseline_pred)
y_test_real = np.expm1(y_test)
baseline_mae = mean_absolute_error(y_test_real, baseline_pred_real)

print("Baseline RMSE:", round(rmse_log, 3)) # RMSE is how far off the log predictions are on average
print("Baseline R²:  ", round(r2_baseline, 3)) # R^2 is how much variance in funding the features capture
print("Baseline MAE: $", f"{baseline_mae:,.2f}") # AME is absolute difference of errors between predicted and actual values

"""The baseline model has an RMSE error of 1.974. e^1.974 = 7.2 meaning a guess is off by a factor of 7.2\, explains 0% of the variance, and the predictions for blindly guessing the average round size of a startup is off by ~$7.34 million per funding round on average.

---
## 6. Model (REQUIRED: at least one)
**Instructions:** Train at least one model you learned in the challenge (linear regression, logistic regression, decision tree, or random forest). Then fill in the summary.

#### Model 1
* **Model type:** Linear Regression
* **Features used:**
  - Founder profile (team_gender, n_founders, has_phd, has_mba, top_ranked_school, is_technical, is_business, is_science, has_degree_data)
  - Deal context (funding_round_type, funded_year, is_first_round)
  - Market & Geography (category_code, country_code)
  - Gender x Funding stage interaction
* **Why I chose this model:** I wanted to predict the amount of funding raised in USD which is numerical therefore I chose linear regression to start with and compare later on with my second model.
"""

from sklearn.linear_model import LinearRegression

# Filter from 2005 onwards
df_clean = df[df["funded_year"] >= 2005].copy()
df_clean["category_code"] = df_clean["category_code"].fillna("Unknown")
df_clean["country_code"] = df_clean["country_code"].fillna("Unknown")

# Group tiny countries (< 30 rounds) into 'Other' so they don't skew the chart
counts = df_clean["country_code"].value_counts()
df_clean["country_code"] = df_clean["country_code"].replace(
    counts[counts < 30].index, "Other"
)

# Convert text columns to numbers
cat_cols = ["team_gender", "funding_round_type", "category_code", "country_code"]
X = pd.get_dummies(
    df_clean[features], columns=cat_cols, drop_first=True, dtype=int
)

# Add gender x stage interactions
for g in ["team_gender_all_female", "team_gender_mixed"]:
  for s in [c for c in X.columns if c.startswith("funding_round_type_")]:
    X[f"{g}_x_{s}"] = X[g] * X[s]

y = df_clean["log_raised"]

# Split by company to prevent data leakage
gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
train_idx, test_idx = next(gss.split(X, y, groups=df_clean["object_id"]))

X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

# Linear regression model:
lr_model = LinearRegression()
lr_model.fit(X_train, y_train)
y_pred = lr_model.predict(X_test)

rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)
mae = mean_absolute_error(np.expm1(y_test), np.expm1(y_pred))

print(f"LinearRegression RMSE: {rmse:.3f}")
print(f"LinearRegression R²:   {r2:.3f}")
print(f"LinearRegression MAE:  ${mae:,.2f}\n")

# gender funding gap vs. all-male teams at every stage
coefs = pd.Series(lr_model.coef_, index=X_train.columns)
stages = sorted(df_clean["funding_round_type"].unique())

for gender in ["all_female", "mixed"]:
  print(f"\n{gender.lower()} vs. all-male")
  base = coefs[f"team_gender_{gender}"]
  for stage in stages:
    inter = f"team_gender_{gender}_x_funding_round_type_{stage}"
    total_gap = base + coefs.get(inter, 0.0)
    pct = (np.exp(total_gap) - 1) * 100
    print(f"  {stage:<16}: {pct:+.1f}%")

"""The linear regression model has an RMSE error of 1.337. e^1.337 = 3.8 meaning a guess is off by a factor of 3.8, explains 55.6% of the variance, and the predictions for blindly guessing the average round size of a startup is off by ~$5.89 million per funding round on average."""

# Convert linear regression predictions and actuals from log-scale back to absolute USD (Millions)
y_test_usd_m = np.exp(y_test) / 1e6
y_pred_usd_m = np.exp(y_pred) / 1e6

# Define bounds for the ideal fit line using absolute millions
min_val = min(y_test_usd_m.min(), y_pred_usd_m.min())
max_val = max(y_test_usd_m.max(), y_pred_usd_m.max())

fig = go.Figure()

# Scatter plot of actual vs predicted values
fig.add_trace(
    go.Scatter(
        x=y_test_usd_m,
        y=y_pred_usd_m,
        mode="markers",
        marker=dict(
            color="#743f9d",
            size=7,
            opacity=0.4,
            line=dict(color="#111111", width=0.5)
        ),
        name="Linear Regression Predictions",
        hovertemplate='Actual: $%{x:.2f}M<br>Predicted: $%{y:.2f}M<extra></extra>'
    )
)

fig.add_trace(
    go.Scatter(
        x=[min_val, max_val],
        y=[min_val, max_val],
        mode="lines",
        line=dict(color="#e8e8e8", dash="dash", width=2),
        name="Ideal Fit (y = x)"
    )
)

fig.update_layout(
    paper_bgcolor="#111111",
    plot_bgcolor="#161616",
    font=dict(color="#e8e8e8", family="Helvetica, Arial"),
    height=550,
    width=650,
    showlegend=True,
    legend=dict(
        x=0.05,
        y=0.95,
        bgcolor="rgba(22, 22, 22, 0.8)",
        bordercolor="#262626",
        borderwidth=1
    ),
    margin=dict(l=60, r=40, t=80, b=60),
    title=dict(
        text="Linear Regression: Actual vs. Predicted Funding (in USD Millions)",
        x=0.02,
        font=dict(size=18),
    )
)

tick_vals = [0.01, 0.1, 1, 10, 100, 1000]
tick_text = ['$0.01M', '$0.1M', '$1M', '$10M', '$100M', '$1000M']

fig.update_xaxes(
    title_text="Actual Raised Funding (USD Millions)",
    gridcolor="#262626",
    zeroline=False,
    type='log',
    tickvals=tick_vals,
    ticktext=tick_text
)
fig.update_yaxes(
    title_text="Predicted Raised Funding (USD Millions)",
    gridcolor="#262626",
    zeroline=False,
    type='log',
    tickvals=tick_vals,
    ticktext=tick_text
)

fig.show()

"""#### Model 2
* **Model type:** LightGBM
* **Features used:**
  - Founder profile (team_gender, n_founders, has_phd, has_mba, top_ranked_school, is_technical, is_business, is_science, has_degree_data)
  - Deal context (funding_round_type, funded_year, is_first_round)
  - Market & Geography (category_code, country_code)
  - Gender x funding stage interaction (gender_x_stage)
* **Why I chose this model:** Using a gradient boosting model will help better reveal complex non-linear patterns compared to linear regression. LightGBM grows trees leaf-by-leaf (vertically) by picking the leaf with the highest loss reduction to achieve higher accuracy.
"""

import lightgbm as lgb
from sklearn.model_selection import GroupKFold

df_lgb = df_clean.copy()
target = "log_raised"

# gender x stage interaction
df_lgb["gender_x_stage"] = (
    df_lgb["team_gender"].astype(str)
    + "_"
    + df_lgb["funding_round_type"].astype(str)
)

cat_cols = [
    "team_gender",
    "funding_round_type",
    "category_code",
    "country_code",
    "gender_x_stage",
]
features_lgb = list(dict.fromkeys(features + ["gender_x_stage"]))

for col in cat_cols:
  df_lgb[col] = df_lgb[col].astype("category")

X_lgb = df_lgb[features_lgb]
y_lgb = df_lgb[target]

X_train_lgb, X_test_lgb = X_lgb.iloc[train_idx], X_lgb.iloc[test_idx]
y_train_lgb, y_test_lgb = y_lgb.iloc[train_idx], y_lgb.iloc[test_idx]
groups_train_lgb = df_lgb["object_id"].iloc[train_idx]

# GroupKFold
gkf = GroupKFold(n_splits=5)
leaf_candidates = [7, 12, 15, 23, 31, 45, 63] # Binary Tree Powers of 2 (2^d - 1)
cv_r2 = {}
cv_rmse = {}
test_preds_per_leaves = {}

for leaves in leaf_candidates:
  fold_r2, fold_rmse = [], []
  fold_test_preds = np.zeros(len(X_test_lgb))

  for tr_idx, val_idx in gkf.split(
      X_train_lgb, y_train_lgb, groups=groups_train_lgb
  ):
    X_tr, y_tr = X_train_lgb.iloc[tr_idx], y_train_lgb.iloc[tr_idx]
    X_val, y_val = X_train_lgb.iloc[val_idx], y_train_lgb.iloc[val_idx]

    model = lgb.LGBMRegressor(
        num_leaves=leaves,
        learning_rate=0.03,
        n_estimators=1500,
        colsample_bytree=0.7,
        subsample=0.8,
        subsample_freq=1,
        min_child_samples=30,
        cat_smooth=30.0,
        reg_alpha=1.0,
        reg_lambda=1.0,
        random_state=42,
        verbose=-1,
    )
    model.fit(
        X_tr,
        y_tr,
        eval_set=[(X_val, y_val)],
        callbacks=[lgb.early_stopping(stopping_rounds=50, verbose=False)],
    )

    val_preds = model.predict(X_val)
    fold_r2.append(r2_score(y_val, val_preds))
    fold_rmse.append(np.sqrt(mean_squared_error(y_val, val_preds)))
    fold_test_preds += model.predict(X_test_lgb) / gkf.n_splits

  cv_r2[leaves] = np.mean(fold_r2)
  cv_rmse[leaves] = np.mean(fold_rmse)
  test_preds_per_leaves[leaves] = fold_test_preds
  print(
      f"Leaves: {leaves:2d} | Val R²: {cv_r2[leaves]:.4f} | Val RMSE:"
      f" {cv_rmse[leaves]:.4f}"
  )

# getting the best tree complexity
best_leaves = max(cv_r2, key=cv_r2.get)
lgb_pred = test_preds_per_leaves[best_leaves]

# LightGBM:
lgb_rmse = np.sqrt(mean_squared_error(y_test_lgb, lgb_pred))
lgb_r2 = r2_score(y_test_lgb, lgb_pred)
lgb_mae = mean_absolute_error(np.expm1(y_test_lgb), np.expm1(lgb_pred))

print(f"LightGBM Test RMSE: {lgb_rmse:.3f}")
print(f"LightGBM Test R²:   {lgb_r2:.3f}")
print(f"LightGBM Test MAE:  ${lgb_mae:,.2f}")

"""The LightGBM model performs very similarly to the linear regression model."""

import numpy as np
import plotly.graph_objects as go

# Convert predictions and actuals from log-scale back to absolute USD (Millions)
y_test_usd_m = np.exp(y_test) / 1e6
lgb_pred_usd_m = np.exp(lgb_pred) / 1e6

# Define bounds for the ideal fit line
min_val = min(y_test_usd_m.min(), lgb_pred_usd_m.min())
max_val = max(y_test_usd_m.max(), lgb_pred_usd_m.max())

fig = go.Figure()

# Scatter plot of actual vs predicted values in USD Millions
fig.add_trace(
    go.Scatter(
        x=y_test_usd_m,
        y=lgb_pred_usd_m,
        mode='markers',
        marker=dict(
            color='#743f9d',
            size=7,
            opacity=0.4,
            line=dict(color='#111111', width=0.5)
        ),
        name='LightGBM Predictions',
        hovertemplate='Actual: $%{x:.2f}M<br>Predicted: $%{y:.2f}M<extra></extra>'
    )
)

# Ideal Fit Line (y = x)
fig.add_trace(
    go.Scatter(
        x=[min_val, max_val],
        y=[min_val, max_val],
        mode='lines',
        line=dict(color='#e8e8e8', dash='dash', width=2),
        name='Ideal Fit (y = x)'
    )
)

fig.update_layout(
    paper_bgcolor='#111111',
    plot_bgcolor='#161616',
    font=dict(color='#e8e8e8', family='Helvetica, Arial'),
    height=550,
    width=650,
    showlegend=True,
    legend=dict(
        x=0.05,
        y=0.95,
        bgcolor='rgba(22, 22, 22, 0.8)',
        bordercolor='#262626',
        borderwidth=1
    ),
    margin=dict(l=60, r=40, t=80, b=60),
    title=dict(
        text='LightGBM: Actual vs. Predicted Funding (in USD Millions)',
        x=0.02,
        font=dict(size=18),
    )
)

# Define clear, readable tick positions and labels on a log scale
tick_vals = [0.01, 0.1, 1, 10, 100, 1000]
tick_text = ['$0.01M', '$0.1M', '$1M', '$10M', '$100M', '$1000M']

fig.update_xaxes(
    title_text='Actual Raised Funding (USD Millions)',
    gridcolor='#262626',
    zeroline=False,
    type='log',
    tickvals=tick_vals,
    ticktext=tick_text
)
fig.update_yaxes(
    title_text='Predicted Raised Funding (USD Millions)',
    gridcolor='#262626',
    zeroline=False,
    type='log',
    tickvals=tick_vals,
    ticktext=tick_text
)

fig.show()

import lightgbm as lgb
import pandas as pd
import numpy as np
import plotly.graph_objects as go

# final model
final_lgb_model = lgb.LGBMRegressor(
    num_leaves=best_leaves,
    learning_rate=0.03,
    n_estimators=1500,
    colsample_bytree=0.7,
    subsample=0.8,
    subsample_freq=1,
    min_child_samples=30,
    cat_smooth=30.0,
    reg_alpha=1.0,
    reg_lambda=1.0,
    random_state=42,
    verbose=-1,
)

final_lgb_model.fit(X_train_lgb, y_train_lgb)

# gain importance - how much a feature reduces prediction error
importances = final_lgb_model.booster_.feature_importance(importance_type="gain")

importance_df = pd.DataFrame(
    {"Feature": X_train_lgb.columns, "Importance": importances}
).sort_values(by="Importance", ascending=True)

fig = go.Figure()

fig.add_trace(
    go.Bar(
        x=importance_df["Importance"],
        y=importance_df["Feature"],
        orientation="h",
        marker=dict(color="#743f9d", line=dict(color="#111111", width=1)),
        opacity=0.85,
    )
)

fig.update_layout(
    paper_bgcolor="#111111",
    plot_bgcolor="#161616",
    font=dict(color="#e8e8e8", family="Helvetica, Arial"),
    height=520,
    width=680,
    showlegend=False,
    margin=dict(l=130, r=40, t=80, b=60),
    title=dict(
        text="Feature Importance in LightGBM (Log Gain)",
        x=0.02,
        font=dict(size=18),
    ),
)

fig.update_xaxes(
    title_text="Importance",
    type="log",
    gridcolor="#262626",
    zeroline=False,
)

fig.update_yaxes(
    title_text="", gridcolor="#262626", zeroline=False, automargin=True
)

fig.show()

"""---
## 7. Evaluation (REQUIRED)
**Instructions:** Pick one metric that fits your question and compare your model to the baseline.

| Model | Metric: R-squared
|---|---|
| Baseline | -0.001 |
| Linear Regression | 0.556 |
| LightGBM | 0.560 |

**Does your model beat the baseline? By how much, and does that difference matter for your question?**

Yes, both machine learning models easily beat the baseline dummy model! While the baseline dummy regressor fails to capture much patterns, the Linear Regression model explains $55.6\%$ of the variance in logged funding amounts, and the percentage goes up slightly to $56.0\%$ with the LightGBM model. Over half of total funding variance confirms that structural factors such as funding stage, stage-by-gender interactions, sector, geography, founder background and year influence how much funding a startup raises. The very slight difference between linear regression and LightGBM show that the relationship between funding round size and the startup data we have is log-linear. Without log-transforming the target, startup funding scales exponentially across stages and is heavily skewed thus non-linear. We had to do this to prevent the huge round outliers from distorting our model.

"""

# Linear Regression
print("Linear Regression")
print(f"R-squared:   {r2:.3f}")

# LightGBM
print("LightGBM")
print("R-squared:", round(r2_score(y_test, lgb_pred), 3))

"""---
## 8. Fairness check (REQUIRED)
**Instructions:** Choose one column that describes a group of people (for example: sex, age group, race, marital status). Check whether your model performs equally well for each group. You don't need to include that column as a feature to check it.

**Group column I checked:** team_gender, gender_x_stage

**What I found (2-3 sentences):** Is the model noticeably better or worse for any group? Why might that be, and who could be harmed?

Without the gender indicators, when lightGBM predicts funding based on everything except gender, it over-predicts what all-female teams raise by +9% and mixed teams by +11% which all-male teams stay around the same. This is expected since all-male teams cover the majority of our dataset so a gender-blind model will learn from the all-male team's characteristics and expects all-female and mixed teams with comparable characteristics to receive more funding than they actually did.
"""

# Drop gender related columns
cols_to_drop = [
    c for c in ["team_gender", "gender_x_stage"] if c in X_train_lgb.columns
]
lgb_blind = lgb.LGBMRegressor(**final_lgb_model.get_params())
lgb_blind.fit(X_train_lgb.drop(columns=cols_to_drop), y_train_lgb)

blind_pred = lgb_blind.predict(X_test_lgb.drop(columns=cols_to_drop))
aware_pred = final_lgb_model.predict(X_test_lgb)

team_test = df_clean["team_gender"].astype(str).iloc[test_idx].values
y_true_all = y_test_lgb.values

# The fairness table
rows = []
for g in ["all_male", "all_female", "mixed"]:
  m = team_test == g
  y_g = y_true_all[m]
  res_b = blind_pred[m] - y_g
  res_a = aware_pred[m] - y_g
  rows.append({
      "Group": g,
      "n": int(m.sum()),
      "R2_blind": r2_score(y_g, blind_pred[m]),
      "RMSE_blind": np.sqrt(mean_squared_error(y_g, blind_pred[m])),
      "R2_aware": r2_score(y_g, aware_pred[m]),
      "RMSE_aware": np.sqrt(mean_squared_error(y_g, aware_pred[m])),
      "Mean_Resid_Blind": res_b.mean(),
      "Mean_Resid_Aware": res_a.mean(),
      "Over-prediction % (blind)": 100 * (np.exp(res_b.mean()) - 1),
  })

fairness_df = pd.DataFrame(rows)
display(fairness_df.round(3))
