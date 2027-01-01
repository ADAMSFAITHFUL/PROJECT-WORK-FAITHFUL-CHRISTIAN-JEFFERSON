"""
Website for predicting commercial property rental values in Accra, Ghana.

Keep these files in the same folder:
  app.py                    this file, the website
  style.css                 the design of the website
  background.jpg            the picture of Accra behind the page
  background.mp4            the video of Accra behind the page (the website also works without it)
  requirements.txt          the libraries the website needs
  rental_model.joblib       the trained model, from rental_results.zip
  .streamlit/config.toml    the main colours of the website

To open the website on your own computer:
  1. pip install -r requirements.txt
  2. streamlit run app.py
"""
import base64
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

FOLDER = Path(__file__).parent
MODEL_FILE = FOLDER / "rental_model.joblib"
PICTURE_FILE = FOLDER / "background.jpg"
VIDEO_FILE = FOLDER / "background.mp4"

# Results from Tables 5.1, 5.3 and 5.5 of the report. Change them if the model is trained again.
MIDDLE_RENTS = {         # GH₵ per m² per month
    "Office, mostly in towers": 169.9,
    "Storage room, in towers": 141.7,
    "Showroom": 120.0,
    "Other, with terrace": 95.0,
    "Shop": 86.0,
    "Warehouse": 45.9,
}
ACCURACY = 74.6          # percent, for all the records
GROUP_ACCURACY = {
    "Advertised warehouses": 82.4,
    "Office towers, recorded rents": 72.7,
    "Advertised shops": 59.1,
    "Advertised offices": 55.0,
    "Advertised showrooms and others": 53.2,
}
DOLLAR_RATE = 11.69      # Ghana cedis to one US dollar, Bank of Ghana, 13 November 2026

# What the user sees, and the word the model was trained with
RENT_TYPES = {"Advertised rent": "Tonaton advert", "Recorded rent": "Broll lease"}
RENT_NOTES = ["The asking price", "Agreed in a lease"]
CURRENCIES = {"Ghana cedis": "GHS", "US dollars": "USD"}
PROPERTY_TYPES = {
    "Office": "Office",
    "Shop": "Shop",
    "Warehouse": "Warehouse",
    "Showroom": "Showroom",
    "Storage room": "Storage",
    "Terrace": "Terrace",
    "Other commercial property": "Other commercial",
}

# The places in the data, under the study area each one belongs to
PLACES = {
    "Old AMA": [
        "Abeka", "Abelemkpe", "Accra Central", "Accra New Town", "Achimota", "Adabraka",
        "Agbogbloshie", "Airport Residential Area", "Asylum Down", "Avenor", "Circle",
        "Dansoman", "Dzorwulu", "East Legon", "Graphic Road", "Kanda", "Kaneshie",
        "Kawukudi", "Lapaz", "North Kaneshie", "Odorkor", "Osu", "Ridge", "Roman Ridge",
        "South Industrial Area", "Sukura", "Tesano", "Tudu", "West Legon",
    ],
    "La Dade Kotopon": ["Airport City", "Cantonments", "La", "Labone", "Tse Addo"],
    "Ga West": ["Ablekuma Manhean", "Amasaman", "Pobiman", "Pokuase", "Sapeiman"],
}
OTHER_PLACES = {
    "Another place in the old AMA": "Old AMA",
    "Another place in La Dade-Kotopon": "La Dade Kotopon",
    "Another place in Ga West": "Ga West",
}

# What the data covered. The website gives a notice when a property is different.
RECORDS = {
    "Tonaton advert": {
        "Warehouse": 161, "Office": 40, "Shop": 39, "Other commercial": 11, "Showroom": 7},
    "Broll lease": {
        "Office": 90, "Storage": 18, "Shop": 13, "Other commercial": 2, "Showroom": 2, "Terrace": 1},
}
FLOOR_AREAS = {
    "Office": (15, 7442), "Shop": (20, 777), "Warehouse": (40, 5000), "Showroom": (162, 6700),
    "Storage": (7, 89), "Other commercial": (64, 1050),
}
LEASE_PLACES = ["Airport City", "Ridge"]
FEW = 5                  # fewer records than this is too few to rely on


@st.cache_resource
def load_model():
    """Open the trained model once and keep it ready."""
    return joblib.load(MODEL_FILE)


def location_list():
    """Every place in alphabetical order, then the three general choices."""
    areas = {place: area for area, places in PLACES.items() for place in places}
    return {**dict(sorted(areas.items())), **OTHER_PLACES}


def predict_rental_value(saved, source, property_type, place, study_area, currency, floor_area):
    """Return the predicted rent in Ghana cedis per square metre per month."""
    known_place = place in saved["places"]
    row = pd.DataFrame([{
        "Source": source,
        "Property type": property_type,
        "Place group": place if known_place else "Other " + study_area,
        "Study area": study_area,
        "Currency": currency,
        "Log area": np.log(float(floor_area)),
    }])
    log_of_rent = saved["model"].predict(saved["columns"].transform(row))
    return float(np.exp(np.asarray(log_of_rent, dtype=float))[0])


def notices(saved, source, property_type, place, currency, floor_area):
    """Say where the property is unlike the records used for training."""
    found = []
    advertised = source == "Tonaton advert"
    kind = "advertised" if advertised else "recorded"
    if RECORDS[source].get(property_type, 0) < FEW:
        found.append(f"The data had few or no {kind} rents for this property type.")
    if not advertised and place not in LEASE_PLACES:
        found.append("The recorded rents were all from Airport City and Ridge.")
    elif advertised and place in LEASE_PLACES:
        found.append(f"The data had few or no advertised rents for {place}.")
    elif place not in saved["places"]:
        found.append("The data had fewer than five records for this place, "
                     "so records from similar places were used together.")
    if advertised and currency == "USD":
        found.append("All the advertised rents in the data were in Ghana cedis.")
    smallest, largest = FLOOR_AREAS.get(property_type, (floor_area, floor_area))
    if not smallest <= floor_area <= largest:
        found.append(f"The floor areas in the data for this property type were "
                     f"{smallest:,} m² to {largest:,} m².")
    return found


def tested_group(source, property_type):
    """Return the group in Table 5.5 that the property belongs to."""
    if source == "Broll lease":
        return "Office towers, recorded rents"
    return {
        "Warehouse": "Advertised warehouses",
        "Shop": "Advertised shops",
        "Office": "Advertised offices",
    }.get(property_type, "Advertised showrooms and others")


def page_design():
    """Join the design in style.css with the picture of Accra."""
    design = (FOLDER / "style.css").read_text(encoding="utf-8")
    if PICTURE_FILE.exists():
        picture = base64.b64encode(PICTURE_FILE.read_bytes()).decode()
        design += f"\n:root {{ --picture: url(data:image/jpeg;base64,{picture}); }}"
    return f"<style>{design}</style>"


def show_background():
    """Show the picture of Accra. On a computer, play the video over it if there is one."""
    st.html(page_design())
    on_phone = "Mobi" in (st.context.headers.get("User-Agent") or "")
    if VIDEO_FILE.exists() and not on_phone:
        with st.container(key="city"):
            st.video(str(VIDEO_FILE), autoplay=True, loop=True, muted=True)


def show_result(value, details, warnings):
    """Show the answer as a road sign, and the notice as a yellow warning sign."""
    source, property_type, place, currency, floor_area = details
    kind = "advertised" if source == "Tonaton advert" else "recorded"
    group = tested_group(source, property_type)
    place = place.replace("Another", "another")
    dollars = ""
    if currency == "USD":
        dollars = (f"<p>This is about US$ {value / DOLLAR_RATE:,.2f} per m² per month, at the rate of "
                   f"GH₵{DOLLAR_RATE} to US$1 on 13 November 2026.</p>")
    st.html(f"""
    <section class="sign">
      <h2>{property_type}, {place}</h2>
      <p>{floor_area:,.0f} m², {kind} rent</p>
      <dl>
        <div><dt>Rental value per m² per month</dt><dd>GH₵ {value:,.2f}</dd></div>
        <div><dt>Total rent per month</dt><dd>GH₵ {value * floor_area:,.0f}</dd></div>
      </dl>
      <p>{group}: half of the predictions in testing were within about
      {100 - GROUP_ACCURACY[group]:.0f}% of the actual rent.</p>
      {dollars}
    </section>""")
    if warnings:
        points = "".join(f"<li>{warning}</li>" for warning in warnings)
        st.html(f"""
        <section class="notice">
          <h2>This prediction is less reliable</h2>
          <ul>{points}</ul>
        </section>""")


def roads(numbers, before="", after=""):
    """Draw a bar chart in which each bar is a road."""
    longest = max(numbers.values())
    return "<ul class='roads'>" + "".join(
        f"<li><span>{name}</span><b>{before}{number}{after}</b>"
        f"<i style='width: {100 * number / longest:.1f}%'></i></li>"
        for name, number in numbers.items()) + "</ul>"


def show_facts(model_name):
    """Show the rents in the records and how well the model did in the tests."""
    st.html(f"""
    <section>
      <h2>What commercial space rents for</h2>
      <p>The middle rent per m² per month in our 384 records, with 304 from the old Accra Metropolitan
      Assembly (AMA), 66 from La Dade-Kotopon and 14 from Ga West.</p>
      {roads(MIDDLE_RENTS, before="GH₵ ")}
    </section>
    <section>
      <h2>How accurate the predictions were</h2>
      <p>The model is {model_name}. It learned from 258 advertised rents and 126 recorded rents. Its
      accuracy in testing was {ACCURACY}% for all the records.</p>
      {roads(GROUP_ACCURACY, after="%")}
    </section>""")


def show_footer():
    st.html("""
    <p><strong>The result is an estimate. It does not replace a valuation by a qualified valuer.</strong></p>
    <p>Final year project, BSc Land Administration and Information Systems, University of Mines and
    Technology, Tarkwa. Faithful Brister Adams, Christian Wilson Anokye and Jefferson Bawa, 2026.</p>
    <p>Picture and video of Accra: LG Sekyere, from Pexels.</p>""")


def ask_for_details(locations):
    """Show the form. Return whether the button was pressed, and the answers."""
    with st.form("property", border=False):
        type_label = st.selectbox("Property type", list(PROPERTY_TYPES), index=None,
                                  placeholder="Choose the property type")
        place = st.selectbox("Location", list(locations), index=None,
                             placeholder="Choose or type the location")
        floor_area = st.number_input("Floor area (m²)", min_value=1.0, max_value=20000.0,
                                     value=None, step=10.0, placeholder="For example, 250")
        currency_label = st.radio("Currency in which the rent is charged", list(CURRENCIES))
        rent_label = st.radio("Type of rent", list(RENT_TYPES), captions=RENT_NOTES)
        pressed = st.form_submit_button("Predict rent", type="primary")
    return pressed, type_label, place, floor_area, currency_label, rent_label


def main():
    st.set_page_config(page_title="Accra Commercial Rent Predictor", page_icon="🏢", layout="wide")
    show_background()

    if not MODEL_FILE.exists():
        st.error("The file rental_model.joblib is missing. Put it in the same folder as app.py.")
        st.stop()
    saved = load_model()
    locations = location_list()

    with st.container(key="page"):
        with st.container(key="intro"):
            st.title("Accra Commercial Rent Predictor", anchor=False)
            st.write("Enter the details of a commercial property to see its predicted rent.")

        with st.container(key="details"):
            pressed, type_label, place, floor_area, currency_label, rent_label = ask_for_details(locations)
            answers = {"property type": type_label, "location": place, "floor area": floor_area}
            missing = [name for name, answer in answers.items() if answer is None]
            if pressed and missing:
                st.error("Please enter the " + " and ".join([", ".join(missing[:-1])] * (len(missing) > 1)
                                                            + missing[-1:]) + ".")

        with st.container(key="answer"):
            if pressed and not missing:
                source, currency = RENT_TYPES[rent_label], CURRENCIES[currency_label]
                property_type, study_area = PROPERTY_TYPES[type_label], locations[place]
                value = round(predict_rental_value(
                    saved, source, property_type, place, study_area, currency, floor_area), 2)
                show_result(value, (source, type_label, place, currency, floor_area), notices(
                    saved, source, property_type, place, currency, floor_area))

    with st.container(key="facts"):
        show_facts(saved["name"])
    with st.container(key="foot"):
        show_footer()


main()
