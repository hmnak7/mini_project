from flask import Flask, render_template, request
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor

app = Flask(__name__)

# --- 데이터 & 모델 준비 ---
df = pd.read_csv(r"C:\temp\2025\subway_app\delay_subway.csv")
df['노선'] = df['노선'].astype(str) + "호선"
df_long = df.melt(
    id_vars=["날짜","노선","방향"],
    value_vars=["첫차~09시","09시~18시","18시~막차"],
    var_name="시간대",
    value_name="지연시간"
)
df_encoded = pd.get_dummies(df_long, columns=["노선","방향","시간대"])
X = df_encoded.drop(columns=["날짜","지연시간"])
y = df_encoded["지연시간"]

X_train, X_test, y_train, y_test = train_test_split(X,y,test_size=0.2,random_state=42)
model = RandomForestRegressor(n_estimators=200, random_state=42)
model.fit(X_train, y_train)

# --- 시간 매핑 ---
def map_time_to_range(hour_str):
    try:
        hour = int(hour_str.replace("시",""))
    except:
        return None
    if 0<=hour<9: return "첫차~09시"
    elif 9<=hour<18: return "09시~18시"
    elif 18<=hour<=23: return "18시~막차"
    else: return None

# --- 예측 함수 ---
def predict_delay(line,direction,hour_str):
    line = line.strip()+"호선" if "호선" not in line else line.strip()
    direction = direction.strip()
    hour = hour_str.replace("시","").strip()
    time_range = map_time_to_range(hour)
    if time_range is None:
        return "시간 입력 오류"
    
    X_new = pd.DataFrame(columns=X.columns)
    for col in X_new.columns: X_new.at[0,col]=0
    for c in [f"노선_{line}", f"방향_{direction}", f"시간대_{time_range}"]:
        if c in X_new.columns: X_new.at[0,c]=1
    pred = model.predict(X_new)[0]
    return f"{line} {direction} {hour}시 예상 지연시간: {pred:.2f}분"

# --- 라우팅 ---
@app.route("/", methods=["GET", "POST"])
def index():
    result = ""
    lines = sorted([col.replace("노선_","") for col in X.columns if "노선_" in col])
    directions = sorted([col.replace("방향_","") for col in X.columns if "방향_" in col])
    
    if request.method == "POST":
        line = request.form.get("line")
        direction = request.form.get("direction")
        hour = request.form.get("hour")
        result = predict_delay(line,direction,hour)
    
    return render_template("index.html", lines=lines, directions=directions, result=result)

if __name__ == "__main__":
    app.run(debug=True)