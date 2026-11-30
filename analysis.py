import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("data/exam_scores.csv")

print("DATA INSPECTION")

print("\nFirst 5 Rows:")
print(df.head())

print("\nDataset Shape:")
print(df.shape)

print("\nData Types:")
print(df.dtypes)

print("\nMissing Values:")
print(df.isnull().sum())

print("\nDuplicate Rows:")
print(df.duplicated().sum())

print("\nSTATISTICAL SUMMARY")

numbers = df.select_dtypes(include="number")

summary = pd.DataFrame()

summary["Mean"] = numbers.mean()
summary["Median"] = numbers.median()
summary["Standard Deviation"] = numbers.std()
summary["IQR"] = numbers.quantile(0.75) - numbers.quantile(0.25)
summary["Skewness"] = numbers.skew()

print(summary.round(2))

print("\nPreferred Measures:")

print("Study Hours: Median and IQR")
print("Attendance: Mean and Standard Deviation")
print("Commute Time: Median and IQR")
print("Midterm Score: Mean and Standard Deviation")
print("Final Score: Mean and Standard Deviation")

print("\nOUTLIER DETECTION")

def find_outliers(column):

    q1 = df[column].quantile(0.25)
    q3 = df[column].quantile(0.75)

    IQR = q3 - q1

    lower = q1 - 1.5 * IQR
    upper = q3 + 1.5 * IQR

    outliers = (df[column] < lower) | (df[column] > upper)

    print("\nColumn:", column)
    print("Lower Limit:", lower)
    print("Upper Limit:", upper)
    print("Total Outliers:", outliers.sum())

    print(df.loc[outliers, ["student_id", column]])

    return outliers


df["commute_outlier"] = find_outliers("commute_minutes")

df["final_score_outlier"] = find_outliers("final_score")

print("\nCommute outliers may be real or recording errors.")
print("High final scores are possible extreme values.")
print("The reason for zero scores is unknown.")
print("No records were deleted.")

plt.figure()

plt.hist(df["commute_minutes"], bins=25, edgecolor="black")

plt.title("Most students have shorter commutes, with a long right tail")
plt.xlabel("Commute Minutes")
plt.ylabel("Number of Students")

plt.tight_layout()
plt.savefig("commute_distribution.png")
plt.close()

print("\nSECTION COMPARISON")

groups = df.groupby("section")["final_score"]

section_summary = pd.DataFrame()

section_summary["Count"] = groups.count()
section_summary["Median"] = groups.median()
section_summary["Standard Deviation"] = groups.std()
section_summary["IQR"] = groups.quantile(0.75) - groups.quantile(0.25)

print(section_summary.round(2))

print("\nAll sections have similar median scores.")
print("Section C has the highest variation.")
print("Section A has the most consistent scores.")

plt.figure()

df.boxplot(column="final_score", by="section")

plt.suptitle("")
plt.title("Section C has the widest spread of final scores")
plt.xlabel("Section")
plt.ylabel("Final Score")

plt.tight_layout()
plt.savefig("section_comparison.png")
plt.close("all")

print("\nCO-RRELATION ANALYSIS")

correlation = df["study_hours_per_week"].corr(df["final_score"])

print("Study Hours and Final Score:", round(correlation, 3))

correlation = df["study_hours_per_week"].corr(df["attendance_pct"])

print("Study Hours and Attendance:", round(correlation, 3))

correlation = df["attendance_pct"].corr(df["final_score"])

print("Attendance and Final Score:", round(correlation, 3))

plt.figure()

plt.scatter(
    df["study_hours_per_week"],
    df["final_score"],
    alpha=0.6
)

plt.title("Study hours have a positive relationship with final scores")
plt.xlabel("Study Hours Per Week")
plt.ylabel("Final Score")

plt.tight_layout()
plt.savefig("study_hours_vs_scores.png")
plt.close()

print("\nATTENDANCE ANALYSIS")

df["attendance_group"] = pd.cut(
    df["attendance_pct"],
    bins=[0, 70, 85, 100],
    labels=["Low", "Medium", "High"],
    include_lowest=True
)

correlations = []

for group in ["Low", "Medium", "High"]:

    students = df[df["attendance_group"] == group]

    correlation = students["study_hours_per_week"].corr(
        students["final_score"]
    )

    correlations.append(correlation)

    print("\nAttendance Group:", group)
    print("Total Students:", len(students))
    print("Correlation:", round(correlation, 3))

plt.figure()

plt.bar(["Low", "Medium", "High"], correlations)

plt.title("Study-score correlation is stronger in higher attendance groups")
plt.xlabel("Attendance Group")
plt.ylabel("Correlation")
plt.ylim(-1, 1)
plt.axhline(0, color="black")

plt.tight_layout()
plt.savefig("attendance_correlation.png")
plt.close()
