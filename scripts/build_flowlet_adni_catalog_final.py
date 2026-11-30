import pandas as pd

INPUT = "/mnt/data/Palmisano/datasets/main_dataset_catalog_multi_visit.csv"
OUTPUT = "/mnt/data/Palmisano/datasets/main_dataset_catalog_final.csv"

df = pd.read_csv(INPUT)


def score_description(description):
    """
    Dà priorità alle immagini ADNI con più preprocessing già applicato.
    Tutte le immagini sono già N3 + Scaled, ma nei duplicati preferiamo
    eventuali GradWarp / B1 correction.
    """
    d = str(description).lower()

    score = 0

    if "gradwarp" in d:
        score += 4

    if "b1" in d:
        score += 3

    if "n3" in d:
        score += 2

    if "scaled" in d:
        score += 1

    # Se è esplicitamente una repeat acquisition,
    # la usiamo solo se non esiste una versione preferibile.
    if "mpr-r" in d or "mpr_r" in d:
        score -= 1

    return score


df["SelectionScore"] = df["Description"].apply(score_description)

# Ordine deterministico:
# migliore preprocessing -> ImageID
df = df.sort_values(
    ["SubjectID", "Visit", "SelectionScore", "ImageID"],
    ascending=[True, True, False, True]
)

before = len(df)

# Una MRI per soggetto per visita
final_df = df.drop_duplicates(
    subset=["SubjectID", "Visit"],
    keep="first"
).copy()

final_df = final_df.drop(columns=["SelectionScore"])

final_df = final_df.sort_values(
    ["SubjectID", "Visit"]
).reset_index(drop=True)

final_df.to_csv(
    OUTPUT,
    index=False
)

print("=" * 60)
print("CATALOGO FINALE FLOWLET")
print("=" * 60)

print("MRI iniziali:               ", before)
print("MRI finali:                 ", len(final_df))
print("MRI duplicate eliminate:    ", before - len(final_df))
print("Soggetti unici:             ", final_df["SubjectID"].nunique())
print()

print("MRI per visita:")
print(final_df["Visit"].value_counts().sort_index())

print()
print("MRI per soggetto:")
print(
    final_df.groupby("SubjectID")
    .size()
    .describe()
)

print()
print("Catalogo salvato in:")
print(OUTPUT)
