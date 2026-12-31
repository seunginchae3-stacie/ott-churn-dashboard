from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# ==========================================
# 0. 페이지 기본 설정 & 공통 상수
# ==========================================
st.set_page_config(page_title="OTT 구독 고객 이탈 분석·예측", page_icon="📺", layout="wide")

DATA_FILE = Path(__file__).parent / "subscription_churn_practice.csv"

C_HIGH = '#e34948'   # 평균보다 이탈률이 높음 / 위험을 높이는 요인 / 이탈 고객
C_LOW = '#2a78d6'    # 평균 이하 / 위험을 낮추는 요인 / 유지 고객
C_LINE = '#6b7280'   # 기준선

PLAN_ORDER = ['Basic', 'Standard', 'Premium']
NUM_MISSING_COLS = ['weekly_watch_hours', 'support_tickets', 'satisfaction_score']
CAT_COLS = ['gender', 'plan_type', 'payment_method']
REQUIRED_COLS = ['customer_id', 'gender', 'age', 'plan_type', 'tenure_months', 'monthly_fee',
                 'weekly_watch_hours', 'support_tickets', 'payment_method', 'satisfaction_score', 'churn']

GENDER_KO = {'Female': '여성', 'Male': '남성'}
PAY_KO = {'Card': '카드', 'Mobile_Pay': '간편결제', 'Bank_Transfer': '계좌이체', 'Unknown': '미등록'}

# 모델 입력 열 -> 화면에 보여 줄 요인 이름 (같은 뜻의 열은 하나로 묶음)
FACTOR_KO = {
    'age': '나이', 'gender': '성별', 'tenure_months': '구독 기간',
    'plan_type': '요금제·구독료', 'monthly_fee': '요금제·구독료',
    'weekly_watch_hours': '주당 시청 시간', 'support_tickets': '문의 횟수',
    'payment_method': '결제 수단', 'satisfaction_score': '만족도',
}

DIM_LABELS = {
    'plan_type': '요금제', 'pay_ko': '결제 수단', 'ticket_group': '문의 횟수',
    'watch_group': '주당 시청 시간', 'tenure_group': '구독 기간',
    'sat_group': '만족도', 'gender_ko': '성별',
}


# ==========================================
# 1. 데이터 불러오기 & 전처리 (노트북과 같은 기준)
# ==========================================
@st.cache_data
def load_raw(source):
    return pd.read_csv(source)


def drop_bad_rows(raw):
    """완전 중복 행과 비정상 나이(0세 이하, 100세 초과) 행 제거"""
    df = raw.drop_duplicates()
    return df[(df['age'] > 0) & (df['age'] <= 100)].reset_index(drop=True)


@st.cache_data
def make_eda(raw):
    """탐색용 데이터: 결제수단 결측은 Unknown, 시청시간·문의는 중앙값, 만족도는 결측 그대로 유지"""
    df = drop_bad_rows(raw)
    df['payment_method'] = df['payment_method'].fillna('Unknown')
    for col in ['weekly_watch_hours', 'support_tickets']:
        df[col] = df[col].fillna(df[col].median())

    def cut(col, bins, labels):
        return pd.cut(df[col], bins=bins, labels=labels, right=False)

    df['watch_group'] = cut('weekly_watch_hours', [0, 3, 6, 10, np.inf],
                            ['3시간 미만', '3~6시간', '6~10시간', '10시간 이상'])
    df['tenure_group'] = cut('tenure_months', [0, 6, 12, 24, 36, np.inf],
                             ['6개월 미만', '6~12개월', '12~24개월', '24~36개월', '36개월 이상'])
    df['sat_group'] = cut('satisfaction_score', [1, 2, 3, 4, 5.1], ['1점대', '2점대', '3점대', '4~5점대'])
    max_t = int(df['support_tickets'].max())
    df['ticket_group'] = pd.Categorical(df['support_tickets'].astype(int).astype(str) + '회',
                                        categories=[f'{i}회' for i in range(max_t + 1)], ordered=True)
    df['plan_type'] = pd.Categorical(df['plan_type'], categories=PLAN_ORDER, ordered=True)
    df['pay_ko'] = df['payment_method'].map(PAY_KO).fillna(df['payment_method'])
    df['gender_ko'] = df['gender'].map(GENDER_KO).fillna(df['gender'])
    return df


def encode(df, columns=None):
    """모델 입력용 변환: 결측 표시 열 추가 -> 결제수단 결측은 Unknown -> 범주형 0/1 변환"""
    X = df.drop(columns=['customer_id', 'churn'], errors='ignore').copy()
    for col in NUM_MISSING_COLS:
        X[f'{col}_is_missing'] = X[col].isna().astype(int)
    X['payment_method'] = X['payment_method'].fillna('Unknown')
    X = pd.get_dummies(X, columns=CAT_COLS, dtype=int)
    return X if columns is None else X.reindex(columns=columns, fill_value=0)


# ==========================================
# 2. 모델 학습 & 채점
# ==========================================
def new_logistic():
    return make_pipeline(StandardScaler(),
                         LogisticRegression(class_weight='balanced', max_iter=1000, random_state=42))


def new_forest():
    return RandomForestClassifier(n_estimators=200, max_depth=6, class_weight='balanced', random_state=42)


def score_all(y_true, prob, threshold=0.5):
    pred = (prob >= threshold).astype(int)
    return {
        '재현율': recall_score(y_true, pred, zero_division=0),
        '정밀도': precision_score(y_true, pred, zero_division=0),
        'F1': f1_score(y_true, pred, zero_division=0),
        '정확도': accuracy_score(y_true, pred),
        'ROC-AUC': roc_auc_score(y_true, prob),
    }


@st.cache_resource(show_spinner="모델을 학습하는 중...")
def train_models(raw):
    df = drop_bad_rows(raw)
    X, y = encode(df), df['churn']

    # (1) 노트북과 같은 80:20 분할로 성능 확인. 중앙값은 학습 데이터에서만 계산
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    med = X_tr[NUM_MISSING_COLS].median()
    X_tr, X_te = X_tr.fillna(med), X_te.fillna(med)
    log_model, rf_model = new_logistic().fit(X_tr, y_tr), new_forest().fit(X_tr, y_tr)
    test = {'y': y_te.to_numpy(),
            '로지스틱 회귀': log_model.predict_proba(X_te)[:, 1],
            '랜덤 포레스트': rf_model.predict_proba(X_te)[:, 1]}
    importance = (pd.Series(rf_model.feature_importances_, index=X.columns)
                  .groupby(factor_of).sum().sort_values(ascending=False))

    # (2) 고객 전체의 위험 점수: 5등분해서, 그 고객을 빼고 학습한 모델로만 채점
    oof = np.zeros(len(X))
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=42).split(X, y):
        m = X.iloc[tr][NUM_MISSING_COLS].median()
        fold = new_logistic().fit(X.iloc[tr].fillna(m), y.iloc[tr])
        oof[te] = fold.predict_proba(X.iloc[te].fillna(m))[:, 1]

    # (3) 새 고객 진단용 모델: 전체 데이터로 학습
    med_all = X[NUM_MISSING_COLS].median()
    final = new_logistic().fit(X.fillna(med_all), y)
    return dict(test=test, importance=importance, oof=oof, final=final,
                medians=med_all, columns=X.columns)


def factor_of(col):
    """'plan_type_Basic', 'support_tickets_is_missing' 같은 모델 열이 어느 요인에 속하는지"""
    return next(ko for key, ko in FACTOR_KO.items() if col.startswith(key))


def diagnose(profile, models):
    """고객 한 명의 위험 점수(0~100)와 요인별 기여도(평균 고객 대비)"""
    x = encode(pd.DataFrame([profile]), models['columns']).fillna(models['medians'])
    pipe = models['final']
    score = float(pipe.predict_proba(x)[0, 1]) * 100
    contrib = pd.Series(pipe[0].transform(x)[0] * pipe[1].coef_[0], index=models['columns'])
    return score, contrib.groupby(factor_of).sum()


def rate_table(df, dim):
    t = df.groupby(dim, observed=True)['churn'].agg(고객수='count', 이탈자='sum').reset_index()
    t['이탈률'] = t['이탈자'] / t['고객수'] * 100
    return t


def rate_bar(df, dim, base, height=300):
    """구간별 이탈률 막대. 전체 평균보다 높으면 빨강, 아니면 파랑"""
    t = rate_table(df, dim)
    if dim == 'pay_ko':
        t = t.sort_values('이탈률', ascending=False)
    fig = go.Figure(go.Bar(
        x=t[dim].astype(str).str.replace(' ', '<br>').str.replace('~', '~<br>') if dim == 'tenure_group'
        else t[dim].astype(str), y=t['이탈률'], width=0.6,
        marker=dict(color=np.where(t['이탈률'] > base, C_HIGH, C_LOW), cornerradius=4),
        text=[f"{r:.1f}%" for r in t['이탈률']], textposition='outside', cliponaxis=False,
        customdata=t[['고객수', '이탈자']],
        hovertemplate='%{x}<br>이탈률 %{y:.1f}%<br>고객 %{customdata[0]}명 중 %{customdata[1]}명 이탈<extra></extra>'))
    fig.add_hline(y=base, line_dash='dash', line_color=C_LINE, line_width=1.5)
    fig.update_layout(height=height, margin=dict(l=0, r=0, t=20, b=0), showlegend=False,
                      yaxis=dict(title='이탈률(%)', range=[0, max(t['이탈률'].max(), base) * 1.2]),
                      xaxis=dict(type='category', tickangle=0))
    return fig


# ==========================================
# 3. 데이터 준비
# ==========================================
if DATA_FILE.exists():
    raw = load_raw(DATA_FILE)
else:
    st.title("📺 OTT 구독 고객 이탈 분석 · 예측 대시보드")
    st.info(f"`{DATA_FILE.name}` 파일이 app.py와 같은 폴더에 없습니다. "
            "파일을 폴더(또는 GitHub 저장소)에 넣거나, 아래에 올리면 바로 볼 수 있어요.")
    up = st.file_uploader("실습 데이터 CSV", type='csv')
    if up is None:
        st.stop()
    raw = load_raw(up)

lost = [c for c in REQUIRED_COLS if c not in raw.columns]
if lost:
    st.error("CSV에 필요한 열이 없습니다: " + ', '.join(lost))
    st.stop()

eda = make_eda(raw)
models = train_models(raw)
base_rate = eda['churn'].mean() * 100
oof_score = models['oof'] * 100

# 위험 등급: 전체 고객 점수 순위 기준 (상위 20% = 높음, 다음 30% = 주의, 나머지 = 낮음)
cut_high, cut_mid = np.quantile(oof_score, [0.8, 0.5])
GRADES = ['높음', '주의', '낮음']
GRADE_ICON = {'높음': '🔴 높음', '주의': '🟡 주의', '낮음': '🟢 낮음'}


def grade_of(score):
    return '높음' if score >= cut_high else '주의' if score >= cut_mid else '낮음'


scored = eda.assign(위험점수=oof_score.round(1), 등급=[grade_of(s) for s in oof_score])
grade_stat = scored.groupby('등급')['churn'].agg(['count', 'mean']).reindex(GRADES)


# ==========================================
# 4. 왼쪽 사이드바: 진단할 고객 조건
# ==========================================
st.sidebar.title("👤 진단할 고객 조건")
st.sidebar.caption("값을 바꾸면 위쪽 지표와 '고객 이탈 진단' 탭이 바로 바뀝니다.")

with st.sidebar.expander("1) 구독 정보", expanded=True):
    plan = st.selectbox("요금제", PLAN_ORDER)
    fee_counts = eda.loc[eda['plan_type'] == plan, 'monthly_fee'].value_counts()
    fee = st.selectbox("월 구독료(원)", sorted(fee_counts.index),
                       index=sorted(fee_counts.index).index(fee_counts.index[0]),
                       format_func=lambda v: f"{v:,}", key=f"fee_{plan}",
                       help="데이터에서 이 요금제 고객이 실제로 내는 금액만 고를 수 있습니다.")
    tenure = st.slider("구독 기간(개월)", 1, int(eda['tenure_months'].max()), 6)
    pay = st.selectbox("결제 수단", list(PAY_KO), format_func=PAY_KO.get)

with st.sidebar.expander("2) 이용 행동", expanded=True):
    watch = st.slider("주당 시청 시간", 0.0, float(np.ceil(eda['weekly_watch_hours'].max())), 4.0, 0.5)
    tickets = st.slider("최근 3개월 문의 횟수", 0, int(eda['support_tickets'].max()), 2)
    answered = st.checkbox("만족도 설문에 응답함", value=True)
    sat = st.slider("만족도 점수", 1.0, 5.0, 3.0, 0.1, disabled=not answered)

with st.sidebar.expander("3) 기본 정보", expanded=False):
    gender = st.selectbox("성별", list(GENDER_KO), format_func=GENDER_KO.get)
    age = st.slider("나이", int(eda['age'].min()), int(eda['age'].max()), 35)

st.sidebar.divider()
st.sidebar.caption("ℹ️ 실습용 **가상** OTT 고객 데이터 기반 데모입니다. 실제 서비스의 고객 정보가 아닙니다.")

profile = dict(gender=gender, age=age, plan_type=plan, tenure_months=tenure, monthly_fee=fee,
               weekly_watch_hours=watch, support_tickets=tickets, payment_method=pay,
               satisfaction_score=sat if answered else np.nan)
my_score, my_contrib = diagnose(profile, models)
my_grade = grade_of(my_score)


# ==========================================
# 5. 메인 화면
# ==========================================
st.title("📺 OTT 구독 고객 이탈 분석 · 예측 대시보드")
st.caption(f"진단 중인 고객: **{plan}** · **구독 {tenure}개월** · **{PAY_KO[pay]}** · **주 {watch:g}시간 시청** · "
           f"**문의 {tickets}회** · **만족도 {f'{sat:.1f}점' if answered else '미응답'}**")

with st.expander("📖 이 앱은 무엇인가요? (처음이라면 펼쳐 보세요)"):
    st.markdown(f"""
**만든 이유**: OTT 고객 이탈 분석 실습에서 찾은 이탈 요인을, 조건을 바꿔 가며 직접 확인할 수 있도록 노트북의 분석을 웹앱으로 옮겼습니다.

| 탭 | 알 수 있는 것 |
|---|---|
| 📊 이탈 요인 분석 | 요금제·결제 수단·문의 횟수 등 구간별 이탈률, 두 조건이 겹칠 때의 이탈률 |
| 🧪 고객 이탈 진단 | 왼쪽에서 정한 고객의 위험 점수가 높은 이유, 조건이 달라지면 점수가 어떻게 바뀌는지 |
| 📋 위험 고객 목록 | 전체 고객을 위험 점수 순으로 정렬한 목록과 CSV 다운로드 |
| 🤖 모델 성능 | 두 모델의 성적, 기준 점수를 바꿀 때 재현율과 정밀도의 변화 |

**데이터 처리**
- 원본 {len(raw):,}행에서 중복 행과 비정상 나이를 제거한 **{len(eda):,}명**을 사용했습니다.
- 결제 수단 결측은 채우지 않고 '미등록(Unknown)'으로 남겼습니다. 결측 자체가 이탈 신호였기 때문입니다.
- 만족도 미응답은 그래프에서는 채우지 않고 응답자만 비교했고, 모델에서는 중앙값으로 채우면서 '미응답' 표시를 함께 넣었습니다.

**위험 점수 읽는 법**
- 0~100점이며 **이탈 확률이 아니라 상대적인 위험 정도**입니다. 소수인 이탈 고객을 놓치지 않도록 가중치를 준 모델이라 실제 확률보다 높게 나옵니다.
- 등급은 전체 고객의 점수 순위로 나눕니다. 상위 20%는 높음, 그다음 30%는 주의, 나머지는 낮음입니다.
""")

g = grade_stat.loc[my_grade]
c1, c2, c3, c4 = st.columns(4)
c1.metric("이 고객의 위험 점수", f"{my_score:.0f}점", f"등급: {GRADE_ICON[my_grade]}", delta_color="off", delta_arrow="off",
          help="이탈 확률이 아니라 0~100 사이의 상대적인 위험 정도입니다.")
c2.metric("같은 등급 고객의 실제 이탈률", f"{g['mean'] * 100:.1f}%", f"{int(g['count']):,}명 기준",
          delta_color="off", delta_arrow="off")
c3.metric("점수를 가장 크게 높인 요인", my_contrib.idxmax() if my_contrib.max() > 0 else "없음",
          "평균 고객과 비교", delta_color="off", delta_arrow="off")
c4.metric("전체 평균 이탈률", f"{base_rate:.1f}%", f"{len(eda):,}명 중 {int(eda['churn'].sum())}명",
          delta_color="off", delta_arrow="off")

tab1, tab2, tab3, tab4 = st.tabs(["📊 이탈 요인 분석", "🧪 고객 이탈 진단", "📋 위험 고객 목록", "🤖 모델 성능"])

# ------------------------------------------
# TAB 1. 이탈 요인 분석 (EDA)
# ------------------------------------------
with tab1:
    st.subheader("어떤 고객이 많이 떠났을까?")
    st.caption(f"점선은 전체 평균 이탈률 {base_rate:.1f}%입니다. 평균보다 높으면 빨강, 낮으면 파랑으로 표시했습니다. "
               "막대에 마우스를 올리면 고객 수가 나와요.")
    dims = ['pay_ko', 'plan_type', 'ticket_group', 'tenure_group', 'watch_group', 'sat_group']
    for row in (dims[:3], dims[3:]):
        for col, dim in zip(st.columns(3), row):
            with col:
                st.markdown(f"**{DIM_LABELS[dim]}별 이탈률**" + (" (설문 응답자만)" if dim == 'sat_group' else ""))
                st.plotly_chart(rate_bar(eda, dim, base_rate), width='stretch', key=f"bar_{dim}")

    st.divider()
    st.subheader("두 조건이 겹치면 이탈률은?")
    h1, h2 = st.columns(2)
    dim_y = h1.selectbox("세로 기준", list(DIM_LABELS), index=0, format_func=DIM_LABELS.get)
    dim_x = h2.selectbox("가로 기준", [d for d in DIM_LABELS if d != dim_y], index=3, format_func=DIM_LABELS.get)
    pair = eda.groupby([dim_y, dim_x], observed=True)['churn'].agg(['count', 'mean'])
    rate = pair['mean'].unstack() * 100
    cnt = pair['count'].unstack().fillna(0).astype(int)
    text = [[f"{rate.iat[i, j]:.0f}%<br>({cnt.iat[i, j]}명)" if cnt.iat[i, j] else "" for j in range(rate.shape[1])]
            for i in range(rate.shape[0])]
    fig = go.Figure(go.Heatmap(
        z=rate.values, x=rate.columns.astype(str), y=rate.index.astype(str), text=text, texttemplate='%{text}',
        colorscale=[[0, '#eef4fc'], [0.5, '#6da7ec'], [1, '#104281']], zmin=0, xgap=2, ygap=2,
        colorbar=dict(title='이탈률(%)'), hovertemplate='%{y} · %{x}<br>%{text}<extra></extra>'))
    fig.update_layout(height=120 + 65 * len(rate), margin=dict(l=0, r=0, t=10, b=0),
                      yaxis=dict(autorange='reversed', type='category'), xaxis=dict(type='category'))
    st.plotly_chart(fig, width='stretch')
    st.caption("괄호 안은 고객 수입니다. 10명 안팎인 칸은 한두 명 차이로 이탈률이 크게 움직이니 참고만 하세요."
               + (" 만족도는 설문 응답자만 포함됩니다." if 'sat_group' in (dim_x, dim_y) else ""))

    st.divider()
    st.subheader("가설 검증 요약")

    def spread(dim):
        t = rate_table(eda, dim)
        return ' → '.join(f"{n} {r:.1f}%" for n, r in zip(t[dim], t['이탈률'])).replace('~', r'\~')  # ~가 취소선으로 바뀌지 않게 처리

    def corr(col):
        return f"상관계수 {eda[col].corr(eda['churn']):+.2f}"

    p = rate_table(eda, 'pay_ko').set_index('pay_ko')['이탈률']
    st.table(pd.DataFrame([
        ['요금제가 높을수록 이탈이 적다', spread('plan_type')],
        ['결제 수단에 따라 이탈이 다르다', ', '.join(f"{k} {v:.1f}%" for k, v in p.sort_values(ascending=False).items())],
        ['문의가 많을수록 이탈이 많다', f"{corr('support_tickets')}, {spread('ticket_group')}"],
        ['만족도가 높을수록 이탈이 적다', f"{corr('satisfaction_score')}, {spread('sat_group')}"],
        ['오래 구독할수록 이탈이 적다', f"{corr('tenure_months')}, {spread('tenure_group')}"],
        ['많이 볼수록 이탈이 적다', f"{corr('weekly_watch_hours')}, {spread('watch_group')}"],
        ['성별·나이는 이탈과 관련이 있다', f"{spread('gender_ko').replace(' → ', ', ')}, 나이 {corr('age')}"],
    ], columns=['가설', '데이터에서 확인한 값']).set_index('가설'))
    st.caption("이탈 여부는 0과 1뿐이라 상관계수가 작게 나오기 쉽습니다. 그래서 구간별 이탈률을 함께 봤습니다.")

# ------------------------------------------
# TAB 2. 고객 이탈 진단 & 조건 바꿔 보기
# ------------------------------------------
with tab2:
    left, right = st.columns([3, 2])
    with left:
        st.subheader("왜 이 점수가 나왔을까?")
        st.caption("평균적인 고객과 비교해 각 조건이 위험 점수를 높였는지(빨강) 낮췄는지(파랑) 보여 줍니다.")
        cs = my_contrib.sort_values(key=np.abs)
        fig = go.Figure(go.Bar(
            x=cs.values, y=cs.index, orientation='h', width=0.6,
            marker=dict(color=np.where(cs > 0, C_HIGH, C_LOW), cornerradius=4),
            text=[f"{v:+.2f}" for v in cs], textposition='outside', cliponaxis=False,
            hovertemplate='%{y}: %{x:+.2f}<extra></extra>'))
        lim = max(cs.abs().max(), 0.5) * 1.25
        fig.update_layout(height=360, margin=dict(l=0, r=0, t=10, b=0), showlegend=False,
                          xaxis=dict(title='← 위험을 낮춤 | 위험을 높임 →', range=[-lim, lim], zeroline=True,
                                     zerolinecolor=C_LINE))
        st.plotly_chart(fig, width='stretch')
    with right:
        st.subheader("등급별 실제 이탈률")
        st.caption("위험 점수로 나눈 등급이 실제 이탈과 맞는지 확인한 표입니다.")
        st.dataframe(pd.DataFrame({
            '등급': [GRADE_ICON[k] for k in GRADES],
            '점수 구간': [f"{cut_high:.0f}점 이상", f"{cut_mid:.0f}~{cut_high:.0f}점", f"{cut_mid:.0f}점 미만"],
            '고객 수': grade_stat['count'].values,
            '실제 이탈률': [f"{v * 100:.1f}%" for v in grade_stat['mean']],
        }), hide_index=True, width='stretch')
        st.caption("각 고객의 점수는 그 고객을 빼고 학습한 모델로 매겼습니다.")

    st.divider()
    st.subheader("조건이 달라지면 점수는 어떻게 바뀔까?")
    st.caption("왼쪽에서 정한 고객을 기준으로, 아래에서 바꾼 조건만 다르게 해서 다시 계산합니다.")
    s1, s2, s3, s4 = st.columns(4)
    # key에 기준값을 넣어, 사이드바 값이 바뀌면 비교 조건도 그 값에서 다시 시작하게 함
    n_plan = s1.selectbox("바꿀 요금제", PLAN_ORDER, index=PLAN_ORDER.index(plan), key=f"n_plan_{plan}")
    n_pay = s2.selectbox("바꿀 결제 수단", list(PAY_KO), index=list(PAY_KO).index(pay), format_func=PAY_KO.get,
                         key=f"n_pay_{pay}")
    n_tickets = s3.slider("바꿀 문의 횟수", 0, int(eda['support_tickets'].max()), tickets, key=f"n_t_{tickets}")
    n_watch = s4.slider("바꿀 주당 시청 시간", 0.0, float(np.ceil(eda['weekly_watch_hours'].max())), watch, 0.5,
                        key=f"n_w_{watch}")
    n_fee = fee if n_plan == plan else eda.loc[eda['plan_type'] == n_plan, 'monthly_fee'].mode()[0]
    changed = {**profile, 'plan_type': n_plan, 'monthly_fee': n_fee, 'payment_method': n_pay,
               'support_tickets': n_tickets, 'weekly_watch_hours': n_watch}
    new_score, _ = diagnose(changed, models)
    m1, m2, m3 = st.columns(3)
    m1.metric("지금 점수", f"{my_score:.0f}점", GRADE_ICON[my_grade], delta_color="off", delta_arrow="off")
    m2.metric("바꾼 뒤 점수", f"{new_score:.0f}점", f"{new_score - my_score:+.1f}점", delta_color="inverse")
    m3.metric("바꾼 뒤 등급", GRADE_ICON[grade_of(new_score)])
    st.caption("⚠️ 데이터에서 함께 나타난 관계를 계산한 값입니다. 실제로 조건을 바꾸면 이탈이 그만큼 줄어든다는 뜻은 아닙니다.")

# ------------------------------------------
# TAB 3. 위험 고객 목록
# ------------------------------------------
with tab3:
    st.subheader("위험 점수가 높은 고객부터 보기")
    f1, f2, f3, f4 = st.columns([2, 2, 2, 1], vertical_alignment='bottom')
    f_grade = f1.multiselect("등급", GRADES, default=['높음'], format_func=GRADE_ICON.get)
    f_plan = f2.multiselect("요금제 필터", PLAN_ORDER, placeholder="전체")
    f_pay = f3.multiselect("결제 수단 필터", list(PAY_KO), format_func=PAY_KO.get, placeholder="전체")
    only_stay = f4.checkbox("유지 고객만", value=True, help="이미 이탈한 고객을 빼고 아직 구독 중인 고객만 봅니다.")

    lst = scored
    if f_grade:
        lst = lst[lst['등급'].isin(f_grade)]
    if f_plan:
        lst = lst[lst['plan_type'].isin(f_plan)]
    if f_pay:
        lst = lst[lst['payment_method'].isin(f_pay)]
    if only_stay:
        lst = lst[lst['churn'] == 0]
    lst = lst.sort_values('위험점수', ascending=False)

    show = pd.DataFrame({
        '고객 ID': lst['customer_id'], '위험 점수': lst['위험점수'], '등급': lst['등급'].map(GRADE_ICON),
        '요금제': lst['plan_type'].astype(str), '구독 기간(개월)': lst['tenure_months'], '결제 수단': lst['pay_ko'],
        '문의 횟수': lst['support_tickets'].astype(int), '주당 시청(시간)': lst['weekly_watch_hours'],
        '만족도': lst['satisfaction_score'], '상태': np.where(lst['churn'] == 1, '이탈', '유지'),
    })
    st.caption(f"조건에 맞는 고객 **{len(show):,}명**")
    if len(show):
        st.dataframe(show, hide_index=True, width='stretch', height=460, column_config={
            '고객 ID': st.column_config.NumberColumn(format="%d"),
            '위험 점수': st.column_config.ProgressColumn(min_value=0, max_value=100, format="%.1f"),
            '만족도': st.column_config.NumberColumn(format="%.1f", help="비어 있으면 설문 미응답입니다."),
        })
        st.caption("문의 횟수와 시청 시간이 비어 있던 고객은 중앙값으로 표시됩니다.")
        st.download_button("⬇️ 목록 CSV 다운로드", show.to_csv(index=False).encode('utf-8-sig'),
                           file_name="위험고객목록.csv", mime="text/csv")
    else:
        st.info("조건에 맞는 고객이 없습니다. 필터를 줄여 보세요.")

# ------------------------------------------
# TAB 4. 모델 성능
# ------------------------------------------
with tab4:
    test = models['test']
    y_te = test['y']
    st.subheader("모델은 이탈 고객을 얼마나 잘 찾았을까?")
    st.caption(f"학습에 쓰지 않은 시험용 고객 {len(y_te)}명(이탈 {int(y_te.sum())}명)으로 채점했습니다. 기준 점수는 50점입니다.")
    names = ['로지스틱 회귀', '랜덤 포레스트']
    st.dataframe(pd.DataFrame([{'모델': n, **score_all(y_te, test[n])} for n in names]).round(3),
                 hide_index=True, width='stretch',
                 column_config={k: st.column_config.NumberColumn(format="%.3f")
                                for k in ['재현율', '정밀도', 'F1', '정확도', 'ROC-AUC']})
    st.caption("재현율: 실제 이탈자 중 찾아낸 비율 · 정밀도: 이탈이라고 예측한 고객 중 실제 이탈자 비율. "
               "이 앱의 위험 점수는 점수의 이유를 요인별로 설명할 수 있는 로지스틱 회귀를 씁니다.")

    st.divider()
    l, r = st.columns(2)
    with l:
        st.subheader("기준 점수를 바꾸면?")
        pick = st.radio("모델", names, horizontal=True)
        th = st.slider("몇 점부터 '이탈 예측'으로 볼까요?", 10, 90, 50, 5)
        s = score_all(y_te, test[pick], th / 100)
        a, b = st.columns(2)
        a.metric("재현율", f"{s['재현율']:.0%}")
        b.metric("정밀도", f"{s['정밀도']:.0%}")
        cm = confusion_matrix(y_te, (test[pick] >= th / 100).astype(int), labels=[0, 1])
        st.dataframe(pd.DataFrame(cm, index=['실제 유지', '실제 이탈'], columns=['유지로 예측', '이탈로 예측']),
                     width='stretch')
        st.caption(f"실제 이탈자 {cm[1].sum()}명 중 {cm[1, 1]}명을 찾고 {cm[1, 0]}명을 놓쳤습니다. "
                   f"떠나지 않은 고객 {cm[0, 1]}명도 이탈로 예측했습니다.")
    with r:
        st.subheader("랜덤 포레스트가 중요하게 본 요인")
        imp = models['importance'].iloc[::-1]
        fig = go.Figure(go.Bar(x=imp.values * 100, y=imp.index, orientation='h', width=0.6,
                               marker=dict(color=C_LOW, cornerradius=4),
                               text=[f"{v * 100:.1f}%" for v in imp], textposition='outside', cliponaxis=False,
                               hovertemplate='%{y}: %{x:.1f}%<extra></extra>'))
        fig.update_layout(height=380, margin=dict(l=0, r=0, t=10, b=0), showlegend=False,
                          xaxis=dict(title='중요도(%, 합계 100)', range=[0, imp.max() * 118]))
        st.plotly_chart(fig, width='stretch')
        st.caption("같은 뜻의 열은 하나로 합쳤습니다. 예를 들어 요금제 3개 열과 구독료는 '요금제·구독료'로 묶었습니다.")
