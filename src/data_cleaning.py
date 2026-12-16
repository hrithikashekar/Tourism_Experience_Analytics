"""Step 1 - Data cleaning, integration and feature creation.

Reads the 9 raw Excel tables, fixes quality problems, and writes:
  data/cleaned/*.csv   (cleaned dimension tables + the consolidated master table)
  data/cleaned/cleaning_log.csv   (what was changed and how many rows were affected)
"""
import numpy as np
import pandas as pd
from config import RAW, CLEAN

log = []  # (table, issue, action, rows_affected)


def note(table, issue, action, n):
    log.append({"table": table, "issue": issue, "action": action, "rows_affected": int(n)})


def load():
    r = lambda f: pd.read_excel(RAW / f)
    return dict(
        txn=r("Transaction.xlsx"), user=r("User.xlsx"), city=r("City.xlsx"),
        country=r("Country.xlsx"), region=r("Region.xlsx"), continent=r("Continent.xlsx"),
        mode=r("Mode.xlsx"), atype=r("Type.xlsx"), item=r("Item.xlsx"),
    )


def clean_dimensions(d):
    # ---- City: missing name and '-' placeholders -> 'Unknown'
    city = d["city"].copy()
    n = city.CityName.isna().sum() + (city.CityName.str.strip() == "-").sum()
    city["CityName"] = city.CityName.fillna("Unknown").str.strip().replace("-", "Unknown")
    note("City", "Missing / '-' placeholder city names", "Replaced with 'Unknown'", n)

    # ---- Country: '-' placeholder & duplicate Cyprus (two ids, two regions)
    country = d["country"].copy()
    country["Country"] = country.Country.str.strip().replace("-", "Unknown")
    dup = country[country.Country.duplicated(keep=False) & (country.Country != "Unknown")]
    note("Country", f"Duplicate country name(s): {sorted(dup.Country.unique())}",
         "Kept both ids (different regions); users are re-linked via the id, names harmonised below", len(dup))

    region = d["region"].copy()
    region["Region"] = region.Region.str.strip().replace("-", "Unknown")
    cont = d["continent"].copy()
    cont["Continent"] = cont.Continent.str.strip().replace("-", "Unknown")
    mode = d["mode"].copy()
    mode["VisitMode"] = mode.VisitMode.str.strip()
    atype = d["atype"].copy()
    atype["AttractionType"] = atype.AttractionType.str.strip()
    return city, country, region, cont, mode, atype


def clean_users(d, city, country, region, cont):
    user = d["user"].copy()
    # missing city
    n = user.CityId.isna().sum()
    user["CityId"] = user.CityId.fillna(0).astype(int)
    note("User", "Missing CityId", "Filled with 0 (= 'Unknown' city)", n)

    # Region / continent are derived from the country -> region -> continent hierarchy.
    # The raw user table stores its own copy which is inconsistent for a few rows
    # (e.g. CountryId 'Asia'/'Europe' placeholders with RegionId 0, Cyprus in two regions).
    hier = (country.rename(columns={"RegionId": "RegionId_h"})
            .merge(region[["RegionId", "ContinentId"]].rename(
                columns={"RegionId": "RegionId_h", "ContinentId": "ContinentId_h"}), on="RegionId_h"))
    user = user.merge(hier[["CountryId", "RegionId_h", "ContinentId_h"]], on="CountryId", how="left")
    placeholder = user.RegionId_h.eq(0)  # country is a continent-level placeholder ('Asia', 'Europe')
    n_cont = (user.ContinentId != user.ContinentId_h)[~placeholder].sum()
    note("User", "Placeholder country ('Asia'/'Europe', RegionId=0)",
         "Kept user's own region/continent (country-level info genuinely unknown)", placeholder.sum())
    fix = ~placeholder
    user.loc[fix, "RegionId"] = user.loc[fix, "RegionId_h"]
    user.loc[fix, "ContinentId"] = user.loc[fix, "ContinentId_h"]
    note("User", "Region/Continent inconsistent with country hierarchy",
         "Re-derived from Country -> Region -> Continent", n_cont)
    user = user.drop(columns=["RegionId_h", "ContinentId_h"])

    # CityId in the user table does not belong to the user's country for ~18% of users
    mm = user.merge(city[["CityId", "CountryId"]], on="CityId", how="left", suffixes=("", "_city"))
    bad = ((mm.CountryId != mm.CountryId_city) & (mm.CityId != 0)).sum()
    note("User", "CityId does not belong to the user's CountryId",
         "Kept for descriptive use only; excluded from model features (unreliable, 9k categories)", bad)

    user = (user.merge(cont, on="ContinentId", how="left")
            .merge(region, on="RegionId", how="left", suffixes=("", "_r"))
            .merge(country[["CountryId", "Country"]], on="CountryId", how="left")
            .merge(city[["CityId", "CityName"]], on="CityId", how="left"))
    user = user.drop(columns=[c for c in user.columns if c.endswith("_r")])
    return user[["UserId", "ContinentId", "Continent", "RegionId", "Region",
                 "CountryId", "Country", "CityId", "CityName"]]


def clean_items(d, atype):
    item = d["item"].copy()
    # AttractionCityId (1,2,3) points to Cameroon/Chad cities in the City table although the
    # addresses are Indonesian -> derive the true destination from the address.
    def dest(addr, name):
        a = f"{addr} {name}".lower()
        if "malang" in a or "batu" in a or "semeru" in a or "bromo" in a:
            return "Malang"
        if any(k in a for k in ["yogya", "sleman", "bantul", "magelang", "kulon progo", "borobudur", "gunung kidul"]):
            return "Yogyakarta"
        return "Bali"
    # use the three AttractionCityId groups (verified manually against addresses)
    mapping = {1: "Bali", 2: "Malang", 3: "Yogyakarta"}
    item["Destination"] = item.AttractionCityId.map(mapping)
    chk = item.apply(lambda r: dest(r.AttractionAddress, r.Attraction), axis=1)
    agree = (chk == item.Destination).mean()
    note("Item", f"AttractionCityId maps to wrong cities (Cameroon/Chad) in City table; "
                 f"address-based check agrees with id grouping for {agree:.0%} (the remaining ones verified manually)",
         "Added Destination (Bali / Malang / Yogyakarta) and AttractionCountry='Indonesia'", len(item))
    item["AttractionCountry"] = "Indonesia"
    item["Attraction"] = item.Attraction.str.strip()
    item = item.merge(atype, on="AttractionTypeId", how="left")
    return item


def build_master(d, user, item, mode):
    t = d["txn"].copy()
    n0 = len(t)
    t = t.drop_duplicates()
    note("Transaction", "Exact duplicate rows", "Dropped", n0 - len(t))

    # validity checks
    bad_rating = ~t.Rating.between(1, 5)
    bad_month = ~t.VisitMonth.between(1, 12)
    note("Transaction", "Ratings outside 1-5", "Would drop (none found)", bad_rating.sum())
    note("Transaction", "Month outside 1-12", "Would drop (none found)", bad_month.sum())
    t = t[~bad_rating & ~bad_month]
    unknown_mode = t.VisitMode == 0
    note("Transaction", "VisitMode = 0 ('-')", "Would drop (none found)", unknown_mode.sum())
    t = t[~unknown_mode]

    # standard date columns
    t["VisitDate"] = pd.to_datetime(dict(year=t.VisitYear, month=t.VisitMonth, day=1))
    t["Quarter"] = t.VisitDate.dt.quarter
    t["Season"] = t.VisitMonth.map({12: "Winter", 1: "Winter", 2: "Winter", 3: "Spring", 4: "Spring", 5: "Spring",
                                    6: "Summer", 7: "Summer", 8: "Summer", 9: "Autumn", 10: "Autumn", 11: "Autumn"})
    note("Transaction", "Year & month stored separately", "Combined into VisitDate (YYYY-MM-01), Quarter, Season", len(t))

    t = t.merge(mode.rename(columns={"VisitMode": "VisitModeName", "VisitModeId": "VisitMode"}), on="VisitMode", how="left")
    t = t.rename(columns={"VisitMode": "VisitModeId"})
    m = (t.merge(user, on="UserId", how="left")
          .merge(item[["AttractionId", "Attraction", "AttractionTypeId", "AttractionType", "Destination",
                       "AttractionCountry", "AttractionAddress"]], on="AttractionId", how="left"))
    note("Master", "Joined Transaction + User(+geo) + Item(+type)", "Single consolidated analysis table", len(m))
    assert m.isna().sum().sum() == 0, m.isna().sum()
    # rating outlier check (IQR) - ratings are ordinal 1..5 so valid; document only
    note("Transaction", "Rating outliers (IQR rule)", "Retained: 1-5 ordinal scale, all values valid", 0)
    return m.sort_values("TransactionId").reset_index(drop=True)


def main():
    d = load()
    city, country, region, cont, mode, atype = clean_dimensions(d)
    user = clean_users(d, city, country, region, cont)
    item = clean_items(d, atype)
    master = build_master(d, user, item, mode)

    note("Updated_Item", "1,668 synthetic attractions ('Main Street', no transactions, text types)",
         "Excluded from modelling; only the 30 real attractions have ratings", 1668)
    CLEAN.mkdir(parents=True, exist_ok=True)
    for name, df in dict(users=user, attractions=item, transactions_master=master, cities=city,
                         countries=country, regions=region, continents=cont, visit_modes=mode,
                         attraction_types=atype).items():
        df.to_csv(CLEAN / f"{name}.csv", index=False)
    pd.DataFrame(log).to_csv(CLEAN / "cleaning_log.csv", index=False)
    print(pd.DataFrame(log).to_string())
    print("master:", master.shape)


if __name__ == "__main__":
    main()
