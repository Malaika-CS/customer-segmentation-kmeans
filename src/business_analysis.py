"""Turn cluster statistics into profiles, names and marketing strategies.

Names and strategies are chosen by rules applied to the computed averages.
They are suggestions to be tested, not findings proven by the data.
"""
import pandas as pd

from src import config

# A cluster mean this many standard deviations from the overall mean is "High"/"Low".
THRESHOLD = 0.5

# (income level, spending level) -> (name, strategy, actions)
RULES = {
    ("High", "High"): ("Affluent High Spenders", "Retain and reward",
                       ["Premium loyalty tier", "Early access to new collections", "Personalised offers"]),
    ("High", "Low"): ("Affluent Careful Spenders", "Convert with value and quality",
                      ["Survey unmet needs", "Highlight quality and warranty", "Invitations to curated events"]),
    ("Low", "High"): ("Enthusiastic Budget Spenders", "Engage with affordable trends",
                      ["Social media campaigns", "Bundles and points rewards", "Avoid pushing credit or overspending"]),
    ("Low", "Low"): ("Budget-Conscious Customers", "Offer everyday value",
                     ["Discount days and coupons", "Essential product bundles", "Low-cost communication channels"]),
}
MIDDLE = ("Moderate Customers", "Grow visit frequency and basket size",
          ["Seasonal promotions", "Cross-selling", "Simple loyalty programme"])


def level(value, mean, std):
    z = (value - mean) / std
    if z > THRESHOLD:
        return "High"
    if z < -THRESHOLD:
        return "Low"
    return "Medium"


def build_profiles(labelled):
    """Calculate statistics per cluster and attach an interpretation."""
    mean = labelled[config.FEATURES].mean()
    std = labelled[config.FEATURES].std()
    rows = []
    for cluster, group in labelled.groupby("Cluster"):
        avg = group[config.FEATURES].mean()
        age = level(avg[config.AGE], mean[config.AGE], std[config.AGE])
        income = level(avg[config.INCOME], mean[config.INCOME], std[config.INCOME])
        spend = level(avg[config.SPENDING], mean[config.SPENDING], std[config.SPENDING])
        name, strategy, actions = RULES.get((income, spend), MIDDLE)
        if (income, spend) not in RULES:
            # Middle groups are told apart by age.
            prefix = "Mature" if avg[config.AGE] > mean[config.AGE] else "Young"
            name = f"{prefix} {name}"
        elif age == "Low":
            name = f"Young {name}"
        rows.append({
            "cluster": cluster,
            "segment": name,
            "customers": len(group),
            "share_pct": 100 * len(group) / len(labelled),
            "avg_age": avg[config.AGE],
            "avg_income": avg[config.INCOME],
            "avg_spending": avg[config.SPENDING],
            "female_pct": 100 * (group[config.GENDER] == "Female").mean(),
            "age_level": age,
            "income_level": income,
            "spending_level": spend,
            "characteristics": f"{age} age, {income.lower()} income, {spend.lower()} spending score",
            "strategy": strategy,
            "actions": "; ".join(actions),
        })
    profiles = pd.DataFrame(rows)
    # Guarantee that every segment name is unique.
    repeated = profiles["segment"].duplicated(keep=False)
    profiles.loc[repeated, "segment"] += " (Group " + profiles.loc[repeated, "cluster"].astype(str) + ")"
    return profiles


def key_insights(profiles):
    """Short summary sentences generated from the profile table."""
    big = profiles.loc[profiles["customers"].idxmax()]
    top = profiles.loc[profiles["avg_spending"].idxmax()]
    low = profiles.loc[profiles["avg_spending"].idxmin()]
    rich = profiles.loc[profiles["avg_income"].idxmax()]
    return [
        f"Largest segment: {big.segment} ({big.customers} customers, {big.share_pct:.1f}%).",
        f"Highest average spending score: {top.segment} ({top.avg_spending:.1f}).",
        f"Lowest average spending score: {low.segment} ({low.avg_spending:.1f}).",
        f"Highest average income: {rich.segment} ({rich.avg_income:.1f} k$, spending score {rich.avg_spending:.1f}).",
    ]
