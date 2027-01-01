from itertools import combinations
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
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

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
# 이탈률을 비교하는 핵심 조건 6가지 (성별·나이는 이탈과 관련이 거의 없어 제외)
SIX_DIMS = ['pay_ko', 'plan_type', 'ticket_group', 'tenure_group', 'watch_group', 'sat_group']
MIN_N = 20   # 이보다 고객이 적은 칸은 이탈률이 우연히 크게 흔들릴 수 있음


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
    z = pd.DataFrame(final[0].transform(X.fillna(med_all)) * final[1].coef_[0], columns=X.columns)
    weight = z.T.groupby(factor_of).sum().T.abs().mean().drop(['나이', '성별'])
    weight = (weight / weight.sum() * 100).sort_values(ascending=False)
    return dict(weight=weight, test=test, importance=importance, oof=oof, final=final,
                medians=med_all, columns=X.columns)


@st.cache_data(show_spinner="조건 조합을 비교하는 중...")
def compare_factor_sets(raw):
    """요인을 하나씩 늘려 가며 예측력(ROC-AUC)을 비교. 채점은 항상 학습에 쓰지 않은 고객으로 함"""
    df = drop_bad_rows(raw)
    X, y = encode(df), df['churn']
    folds = list(StratifiedKFold(5, shuffle=True, random_state=42).split(X, y))

    def auc(cols, interact=False):
        prob = np.zeros(len(X))
        for tr, te in folds:
            m = X.iloc[tr][NUM_MISSING_COLS].median()
            model = new_logistic()
            if interact:
                model = make_pipeline(StandardScaler(), PolynomialFeatures(2, interaction_only=True, include_bias=False),
                                      StandardScaler(), LogisticRegression(class_weight='balanced', max_iter=3000))
            model.fit(X.iloc[tr].fillna(m)[cols], y.iloc[tr])
            prob[te] = model.predict_proba(X.iloc[te].fillna(m)[cols])[:, 1]
        return roc_auc_score(y, prob)

    def cols_of(factors):
        return [c for c in X.columns if factor_of(c) in factors]

    left = [f for f in dict.fromkeys(FACTOR_KO.values()) if f not in ('나이', '성별')]
    chosen, steps = [], []
    while left:
        best_auc, best = max((auc(cols_of(chosen + [f])), f) for f in left)
        chosen.append(best)
        left.remove(best)
        steps.append((len(chosen), best, best_auc))
    six = cols_of(chosen)
    return dict(steps=steps, interact=auc(six, interact=True),
                no_fee=auc([c for c in six if c != 'monthly_fee']))


@st.cache_data
def vif_table(raw):
    """분산팽창계수(VIF): 한 변수가 다른 변수들과 얼마나 겹치는지. 보통 10 이상이면 겹침이 심하다고 봄"""
    X = encode(drop_bad_rows(raw))
    X = X.fillna(X.median()).drop(columns=['gender_Male', 'plan_type_Basic', 'payment_method_Card'])
    v = pd.Series(np.diag(np.linalg.inv(X.corr().to_numpy())), index=X.columns)
    return v[~v.index.str.endswith('_is_missing')].sort_values(ascending=False)


@st.cache_data
def combo_table(scored, dims, k):
    """조건 k개를 겹친 모든 조합의 고객 수·이탈자·이탈률·평균 위험 점수"""
    out = []
    for c in combinations(dims, k):
        g = scored.groupby(list(c), observed=True).agg(고객수=('churn', 'count'), 이탈자=('churn', 'sum'),
                                                       평균점수=('위험점수', 'mean')).reset_index()
        g['조합'] = [' + '.join(f"{DIM_LABELS[d]} {v}" for d, v in zip(c, row)) for row in g[list(c)].to_numpy()]
        out.append(g[['조합', '고객수', '이탈자', '평균점수']])
    t = pd.concat(out, ignore_index=True)
    t['이탈률'] = t['이탈자'] / t['고객수'] * 100
    return t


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


def rate_bar(df, dim, base, y_max, height=300):
    """구간별 이탈률 막대. 전체 평균보다 높으면 빨강, 아니면 파랑"""
    t = rate_table(df, dim)
    if dim == 'pay_ko':
        t = t.sort_values('이탈률', ascending=False)
    names = t[dim].astype(str)
    if dim == 'tenure_group':
        names = names.str.replace(' ', '<br>').str.replace('~', '~<br>')
    people = t['이탈자'].astype(str) + '/' + t['고객수'].astype(str)   # 이탈률 옆에 항상 인원수를 함께 표시
    fig = go.Figure(go.Bar(
        x=names + '<br>' + people, y=t['이탈률'], width=0.6,
        marker=dict(color=np.where(t['이탈률'] > base, C_HIGH, C_LOW), cornerradius=4),
        customdata=t[['고객수', '이탈자']],
        hovertemplate='이탈률 %{y:.1f}%<br>고객 %{customdata[0]}명 중 %{customdata[1]}명 이탈<extra></extra>'))
    fig.add_hline(y=base, line_dash='dash', line_color=C_LINE, line_width=1.5)
    # 숫자가 평균 점선과 겹치는 막대는 숫자를 점선 위로 올림
    label_y = np.where((t['이탈률'] <= base) & (t['이탈률'] + y_max * 0.09 > base), base, t['이탈률'])
    fig.add_trace(go.Scatter(x=fig.data[0].x, y=label_y, mode='text', text=[f"{r:.1f}%" for r in t['이탈률']],
                             textposition='top center', textfont_size=11, cliponaxis=False, hoverinfo='skip'))
    fig.update_layout(height=height, margin=dict(l=0, r=0, t=20, b=0), showlegend=False,
                      yaxis=dict(title='이탈률(%)', range=[0, y_max], dtick=20),
                      xaxis=dict(type='category', tickangle=0, tickfont_size=11))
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
grade_stat = scored.groupby('등급')['churn'].agg(['count', 'sum', 'mean']).reindex(GRADES)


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
st.markdown("**👥 보는 사람**: OTT 고객 유지(리텐션)·마케팅 담당자  \n"
            "**✅ 결정할 것**: 어떤 고객에게 먼저 연락하고, 어떤 이탈 요인부터 개선할지")

st.markdown("**전체 고객 현황** (고정값)")
o1, o2, o3 = st.columns(3)
o1.metric("전체 평균 이탈률", f"{base_rate:.1f}%",
          help=f"{len(eda):,}명 중 {int(eda['churn'].sum())}명이 이탈했습니다.")
o2.metric("분석한 고객", f"{len(eda):,}명")
o3.metric("이탈한 고객", f"{int(eda['churn'].sum()):,}명")

with st.expander("📖 이 앱은 무엇인가요? (처음이라면 펼쳐 보세요)"):
    st.markdown(f"""
**만든 이유**: OTT 고객 이탈 분석 실습에서 찾은 이탈 요인을, 조건을 바꿔 가며 직접 확인할 수 있도록 노트북의 분석을 웹앱으로 옮겼습니다.

| 탭 | 알 수 있는 것 | 이 화면으로 결정할 것 |
|---|---|---|
| 📊 이탈 요인 분석 | 구간별 이탈률, 이탈률이 높은 조건 조합, 낮은 만족도 고객의 비율 | 어떤 이탈 요인과 고객 그룹부터 개선할지 |
| 🧪 고객 이탈 진단 | 고객 한 명의 위험 점수와 이유, 조건이 달라질 때의 점수 | 이 고객에게 어떤 문제부터 확인할지 |
| 📋 위험 고객 목록 | 위험 점수 순 고객 목록과 CSV 다운로드 | 누구에게 먼저 연락할지 |
| 🤖 모델 성능 | 두 모델의 성적, 변수끼리 겹치는 정도, 기준 점수별 변화 | 몇 점부터 위험 고객으로 볼지 |
| 🧩 추가로 필요한 데이터 | 지금 데이터로 답할 수 없는 질문, 설문 초안 | 앞으로 어떤 데이터를 모을지 |

**데이터 처리**
- 원본 {len(raw):,}행에서 중복 행과 비정상 나이를 제거한 **{len(eda):,}명**을 사용했습니다.
- 결제 수단 결측은 채우지 않고 '미등록(Unknown)'으로 남겼습니다. 결측 자체가 이탈 신호였기 때문입니다.
- 만족도 미응답은 그래프에서는 채우지 않고 응답자만 비교했고, 모델에서는 중앙값으로 채우면서 '미응답' 표시를 함께 넣었습니다.

**위험 점수 읽는 법**
- 0~100점이며 **이탈 확률이 아니라 상대적인 위험 정도**입니다. 소수인 이탈 고객을 놓치지 않도록 가중치를 준 모델이라 실제 확률보다 높게 나옵니다.
- 등급은 전체 고객의 점수 순위로 나눕니다. 상위 20%는 높음, 그다음 30%는 주의, 나머지는 낮음입니다.
""")

st.markdown("**진단 중인 고객** (왼쪽 조건에 따라 바뀜)")
st.caption(f"**{plan}** · **구독 {tenure}개월** · **{PAY_KO[pay]}** · **주 {watch:g}시간 시청** · "
           f"**문의 {tickets}회** · **만족도 {f'{sat:.1f}점' if answered else '미응답'}**")

g = grade_stat.loc[my_grade]
c1, c2, c3 = st.columns(3)
c1.metric("이 고객의 위험 점수", f"{my_score:.0f}점", f"등급: {GRADE_ICON[my_grade]}", delta_color="off", delta_arrow="off",
          help="이탈 확률이 아니라 0~100 사이의 상대적인 위험 정도입니다.")
c2.metric("같은 등급 고객의 실제 이탈률", f"{g['mean'] * 100:.1f}%", f"{int(g['count']):,}명 중 {int(g['sum']):,}명",
          delta_color="off", delta_arrow="off")
c3.metric("점수를 가장 크게 높인 요인", my_contrib.idxmax() if my_contrib.max() > 0 else "없음",
          "평균 고객과 비교", delta_color="off", delta_arrow="off")

tab1, tab2, tab3, tab4, tab5 = st.tabs(["📊 이탈 요인 분석", "🧪 고객 이탈 진단", "📋 위험 고객 목록", "🤖 모델 성능",
                                        "🧩 추가로 필요한 데이터"])

# ------------------------------------------
# TAB 1. 이탈 요인 분석 (EDA)
# ------------------------------------------
with tab1:
    st.markdown("✅ **결정할 것**: 어떤 이탈 요인과 고객 그룹부터 개선할지")
    st.subheader("어떤 고객이 많이 떠났을까?")
    st.caption(f"점선은 전체 평균 이탈률 {base_rate:.1f}%입니다. 평균보다 높으면 빨강, 낮으면 파랑으로 표시했습니다. "
               "여섯 그래프의 세로축을 똑같이 맞춰 막대 길이를 서로 비교할 수 있습니다. 막대 아래 숫자는 이탈자/고객 수(명)예요.")
    y_max = max(rate_table(eda, d)['이탈률'].max() for d in SIX_DIMS) * 1.1
    for row in (SIX_DIMS[:3], SIX_DIMS[3:]):
        for col, dim in zip(st.columns(3), row):
            with col:
                st.markdown(f"**{DIM_LABELS[dim]}별 이탈률**" + (" (설문 응답자만)" if dim == 'sat_group' else ""))
                st.plotly_chart(rate_bar(eda, dim, base_rate, y_max), width='stretch', key=f"bar_{dim}")

    st.divider()
    st.subheader("낮은 만족도를 준 고객은 얼마나 될까?")
    n_all, n_churn = len(eda), int(eda['churn'].sum())
    low = eda[eda['satisfaction_score'] < 3]
    n_resp, low_churn = int(eda['satisfaction_score'].notna().sum()), int(low['churn'].sum())
    q1, q2, q3, q4 = st.columns(4)
    q1.metric("전체 고객 중 1·2점대", f"{len(low) / n_all:.1%}", f"{n_all:,}명 중 {len(low)}명",
              delta_color="off", delta_arrow="off")
    q2.metric("설문 응답자 중 1·2점대", f"{len(low) / n_resp:.1%}", f"{n_resp:,}명 중 {len(low)}명",
              delta_color="off", delta_arrow="off")
    q3.metric("1·2점대 고객의 이탈률", f"{low_churn / len(low):.1%}" if len(low) else "-",
              f"{len(low)}명 중 {low_churn}명", delta_color="off", delta_arrow="off")
    q4.metric("전체 이탈자 중 1·2점대", f"{low_churn / n_churn:.1%}", f"{n_churn}명 중 {low_churn}명",
              delta_color="off", delta_arrow="off")
    sat_all = eda.assign(만족도=eda['sat_group'].cat.add_categories('미응답').fillna('미응답'))
    sat_t = rate_table(sat_all, '만족도')
    st.dataframe(pd.DataFrame({
        '만족도': sat_t['만족도'].astype(str), '고객 수': sat_t['고객수'],
        '전체 고객 중 비율': (sat_t['고객수'] / n_all * 100).map('{:.1f}%'.format),
        '이탈자': sat_t['이탈자'], '이탈률': sat_t['이탈률'].map('{:.1f}%'.format),
        '전체 고객 중 이탈자 비율': (sat_t['이탈자'] / n_all * 100).map('{:.1f}%'.format),
    }), hide_index=True, width='stretch')
    st.caption("1점대는 1점 이상 2점 미만, 2점대는 2점 이상 3점 미만입니다. 만족도를 남기지 않은 고객이 많으니 미응답 줄도 함께 봐 주세요.")

    st.divider()
    st.subheader("어떤 조합에서 가장 많이 떠났을까?")
    w_col, c_col = st.columns([2, 3])
    with w_col:
        st.markdown("**조건별 가중치**")
        wt = models['weight'].iloc[::-1]
        fig = go.Figure(go.Bar(x=wt.values, y=wt.index, orientation='h', width=0.6,
                               marker=dict(color=C_LOW, cornerradius=4),
                               text=[f"{v:.0f}%" for v in wt], textposition='outside', cliponaxis=False,
                               hovertemplate='%{y}: %{x:.1f}%<extra></extra>'))
        fig.update_layout(height=300, margin=dict(l=0, r=0, t=10, b=0), showlegend=False,
                          xaxis=dict(title='가중치(%, 합계 100)', range=[0, wt.max() * 1.2]))
        st.plotly_chart(fig, width='stretch')
        st.caption("사람이 정한 값이 아니라 모델이 데이터에서 배운 값입니다. 여섯 조건을 한꺼번에 넣었을 때 "
                   "각 조건이 위험 점수를 평균적으로 얼마나 움직이는지 나타냅니다. 결제 수단 미등록처럼 해당 고객이 적은 조건은 "
                   "그 고객에게 영향이 커도 전체 가중치는 작게 나옵니다.")
    with c_col:
        st.markdown("**조건 조합 순위 TOP 10**")
        k1, k2 = st.columns(2)
        k = k1.radio("겹칠 조건 수", [2, 3], horizontal=True, format_func=lambda v: f"{v}개")
        by = k2.radio("정렬 기준", ["실제 이탈률", "가중치 반영 위험 점수"], horizontal=True)
        use = st.multiselect("비교할 조건", SIX_DIMS, default=SIX_DIMS, format_func=DIM_LABELS.get)
        min_n = st.slider("조합별 최소 고객 수", 5, 50, MIN_N, 5,
                          help="고객이 너무 적은 조합은 한두 명만 떠나도 이탈률이 크게 뛰어서 순위에서 뺍니다.")
    if len(use) < k:
        st.info(f"비교할 조건을 {k}개 이상 골라 주세요.")
    else:
        combos = combo_table(scored, tuple(use), k)
        enough = combos[combos['고객수'] >= min_n]
        top = enough.sort_values('이탈률' if by == "실제 이탈률" else '평균점수', ascending=False).head(10)
        st.dataframe(pd.DataFrame({
            '조합': top['조합'], '실제 이탈률': top['이탈률'],
            '이탈 인원': [f"{n}명 중 {c}명" for n, c in zip(top['고객수'], top['이탈자'])], '평균 위험 점수': top['평균점수'],
        }), hide_index=True, width='stretch', column_config={
            '조합': st.column_config.TextColumn(width='large'),
            '실제 이탈률': st.column_config.NumberColumn(format="%.1f%%"),
            '평균 위험 점수': st.column_config.NumberColumn(format="%.0f점")})
        st.caption(f"가능한 조합 {len(combos):,}개 중 고객이 {min_n}명 이상인 {len(enough):,}개만 비교했습니다. "
                   "만족도가 들어간 조합은 설문 응답자만 포함됩니다.")

    st.divider()
    st.subheader("두 조건이 겹치면 이탈률은?")
    h1, h2 = st.columns(2)
    dim_y = h1.selectbox("세로 기준", list(DIM_LABELS), index=0, format_func=DIM_LABELS.get)
    dim_x = h2.selectbox("가로 기준", [d for d in DIM_LABELS if d != dim_y], index=3, format_func=DIM_LABELS.get)
    pair = eda.groupby([dim_y, dim_x], observed=True)['churn'].agg(['count', 'sum', 'mean'])
    rate = pair['mean'].unstack() * 100
    cnt = pair['count'].unstack().fillna(0).astype(int)
    left_n = pair['sum'].unstack().fillna(0).astype(int)
    text = [[f"{rate.iat[i, j]:.0f}%{'*' if cnt.iat[i, j] < MIN_N else ''}<br>{left_n.iat[i, j]}/{cnt.iat[i, j]}명" if cnt.iat[i, j] else "" for j in range(rate.shape[1])]
            for i in range(rate.shape[0])]
    fig = go.Figure(go.Heatmap(
        z=rate.values, x=rate.columns.astype(str), y=rate.index.astype(str), text=text, texttemplate='%{text}',
        colorscale=[[0, '#eef4fc'], [0.5, '#6da7ec'], [1, '#104281']], zmin=0, xgap=2, ygap=2,
        colorbar=dict(title='이탈률(%)'), hovertemplate='%{y} · %{x}<br>%{text}<extra></extra>'))
    fig.update_layout(height=120 + 65 * len(rate), margin=dict(l=0, r=0, t=10, b=0),
                      yaxis=dict(autorange='reversed', type='category'), xaxis=dict(type='category'))
    st.plotly_chart(fig, width='stretch')
    st.caption(f"아래 숫자는 이탈자/고객 수입니다. * 표시는 {MIN_N}명 미만인 칸으로, 한두 명 차이로 이탈률이 크게 움직이니 참고만 하세요."
               + (" 만족도는 설문 응답자만 포함됩니다." if 'sat_group' in (dim_x, dim_y) else ""))

    st.markdown("**두 조건만 보면 충분할까?**")
    sets = compare_factor_sets(raw)
    steps = sets['steps']
    fig = go.Figure(go.Scatter(
        x=[f"{n}개<br>+{f}" if n > 1 else f"1개<br>{f}" for n, f, _ in steps], y=[v for *_, v in steps],
        mode='lines+markers+text', line=dict(color=C_LOW, width=2), marker=dict(size=9),
        text=[f"{v:.3f}" for *_, v in steps], textposition='top center', cliponaxis=False,
        hovertemplate='%{x}<br>ROC-AUC %{y:.3f}<extra></extra>'))
    fig.update_layout(height=300, margin=dict(l=0, r=0, t=20, b=0), showlegend=False,
                      yaxis=dict(title='예측력(ROC-AUC)', range=[0.5, 1]), xaxis=dict(type='category', tickangle=0))
    st.plotly_chart(fig, width='stretch')
    st.caption(f"예측에 가장 도움이 되는 조건부터 하나씩 더한 결과입니다. 0.5는 찍는 수준, 1은 완벽한 구분을 뜻합니다. "
               f"두 조건일 때 {steps[1][2]:.3f}, 여섯 조건을 모두 쓰면 {steps[-1][2]:.3f}입니다. "
               f"조건끼리 서로 영향을 키우는 효과까지 모델에 넣으면 {sets['interact']:.3f}"
               + ("로 더 좋아지지 않았습니다." if sets['interact'] <= steps[-1][2] else "입니다."))

    st.divider()
    st.subheader("가설 검증 요약")

    def spread(dim):
        t = rate_table(eda, dim)
        if dim == 'pay_ko':
            t = t.sort_values('이탈률', ascending=False)
        return ' → '.join(f"{n} {r:.1f}%({c}/{m}명)"
                          for n, r, c, m in zip(t[dim], t['이탈률'], t['이탈자'], t['고객수'])).replace('~', r'\~')  # ~가 취소선으로 바뀌지 않게 처리

    def corr(col):
        return f"상관계수 {eda[col].corr(eda['churn']):+.2f}"

    st.table(pd.DataFrame([
        ['요금제가 높을수록 이탈이 적다', spread('plan_type')],
        ['결제 수단에 따라 이탈이 다르다', spread('pay_ko').replace(' → ', ', ')],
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
    st.markdown("✅ **결정할 것**: 이 고객에게 어떤 문제부터 확인할지")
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
            '실제 이탈률': [f"{v * 100:.1f}%" for v in grade_stat['mean']],
            '인원': [f"{n}명 중 {c}명" for n, c in zip(grade_stat['count'], grade_stat['sum'])],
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
    st.markdown("✅ **결정할 것**: 누구에게 먼저 연락할지")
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
    st.markdown("✅ **결정할 것**: 몇 점부터 위험 고객으로 볼지")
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

    st.divider()
    st.subheader("변수끼리 서로 겹치지는 않을까?")
    u1, u2 = st.columns([3, 2])
    with u1:
        st.markdown("**변수 간 상관계수**")
        num_ko = {'tenure_months': '구독 기간', 'monthly_fee': '구독료', 'weekly_watch_hours': '시청 시간',
                  'support_tickets': '문의 횟수', 'satisfaction_score': '만족도', 'age': '나이', 'churn': '이탈 여부'}
        cor = eda[list(num_ko)].corr().rename(index=num_ko, columns=num_ko)
        fig = go.Figure(go.Heatmap(
            z=cor.values, x=cor.columns, y=cor.index, text=cor.round(2).values, texttemplate='%{text:.2f}',
            colorscale=[[0, C_LOW], [0.5, '#f0efec'], [1, C_HIGH]], zmin=-1, zmax=1, xgap=2, ygap=2,
            hovertemplate='%{y} · %{x}: %{z:.2f}<extra></extra>'))
        fig.update_layout(height=380, margin=dict(l=0, r=0, t=10, b=0), yaxis=dict(autorange='reversed'))
        st.plotly_chart(fig, width='stretch')
        st.caption("1이나 -1에 가까울수록 함께 움직이고, 0에 가까우면 관련이 적습니다.")
    with u2:
        st.markdown("**변수별 겹침 정도(VIF)**")
        vif = vif_table(raw)
        vif_ko = {'plan_type_Premium': '요금제: Premium', 'plan_type_Standard': '요금제: Standard',
                  'gender_Female': '성별', 'payment_method_Unknown': '결제 수단: 미등록',
                  'payment_method_Mobile_Pay': '결제 수단: 간편결제',
                  'payment_method_Bank_Transfer': '결제 수단: 계좌이체', 'tenure_months': '구독 기간',
                  'monthly_fee': '구독료', 'weekly_watch_hours': '시청 시간', 'support_tickets': '문의 횟수',
                  'satisfaction_score': '만족도', 'age': '나이'}
        st.dataframe(pd.DataFrame({'변수': [vif_ko.get(c, c) for c in vif.index], 'VIF': vif.to_numpy()}),
                     hide_index=True, width='stretch', height=380,
                     column_config={'VIF': st.column_config.NumberColumn(format="%.1f")})
        st.caption("1이면 겹치지 않고, 보통 10 이상이면 많이 겹친다고 봅니다.")
    st.markdown(f"""
- 로지스틱 회귀는 모든 변수를 한꺼번에 넣고, 다른 조건이 같을 때의 영향을 계산합니다.
- 요금제와 구독료는 서로 많이 겹치는 정보라서 점수의 이유를 보여 줄 때 하나로 묶었습니다. 구독료를 빼고 다시 예측해도 ROC-AUC는 {sets['steps'][-1][2]:.3f}에서 {sets['no_fee']:.3f}입니다.
- 문의 횟수와 만족도도 상관계수 {cor.loc['문의 횟수', '만족도']:.2f}로 함께 움직입니다. 그래서 두 변수의 영향은 따로 떼기보다 함께 보는 편이 안전합니다.
""")

# ------------------------------------------
# TAB 5. 추가로 필요한 데이터
# ------------------------------------------
with tab5:
    st.markdown("✅ **결정할 것**: 앞으로 어떤 데이터를 모을지")
    st.subheader("지금 데이터로는 답할 수 없는 질문")
    st.caption("현재 CSV에는 해지 이유, 요금제 변경 이력, 마지막 시청일 열이 없습니다. 아래는 수치가 아니라 앞으로 모아야 할 항목입니다.")
    st.table(pd.DataFrame([
        ['왜 해지했을까?', '해지 이유, 해지일', '시청 시간·요금제·구독 기간 그룹별 해지 이유 비율'],
        ['안 본 지 얼마나 됐을 때 해지할까?', '마지막 시청일, 해지를 결심한 시점', '미시청 기간별 해지 비율'],
        ['누가 하위 요금제로 내려갈까?', '변경 전·후 요금제, 변경일, 변경 이유', '요금제 전환율, 다운그레이드 후 해지율'],
        ['시청이 줄면 해지로 이어질까?', '고객별 주간 시청 시간 기록', '시청 감소 폭별 해지율'],
    ], columns=['질문', '필요한 데이터', '만들 수 있는 지표']).set_index('질문'))

    st.subheader("설문 초안")
    st.caption("모두 객관식이고 선택 응답입니다. 고객 ID와 함께 저장하면 지금 데이터의 시청 시간·요금제 그룹과 연결해 볼 수 있습니다.")
    v1, v2 = st.columns(2)
    with v1:
        st.markdown("""
**해지할 때**

1. 해지하는 가장 큰 이유는 무엇인가요? (1개 선택)
    - 볼 만한 콘텐츠가 없어서
    - 요금이 부담돼서
    - 시청할 시간이 없어서
    - 다른 OTT로 옮기려고
    - 앱 오류나 화질이 불편해서
    - 고객센터 답변이 만족스럽지 않아서
    - 보고 싶던 콘텐츠를 다 봐서
    - 기타
2. 마지막으로 시청한 지 얼마나 됐나요?
    - 1주 이내 / 1개월 이내 / 3개월 이내 / 3개월보다 전
3. 해지를 처음 생각한 때는 언제인가요?
    - 오늘 / 1주 이내 / 1개월 이내 / 1개월보다 전
4. 다시 구독한다면 무엇 때문일까요? (2개까지 선택)
    - 새 콘텐츠 / 할인 / 더 저렴한 요금제 / 기능 개선 / 다시 구독할 생각 없음
""")
    with v2:
        st.markdown("""
**요금제를 바꿀 때**

1. 요금제를 바꾸는 가장 큰 이유는 무엇인가요? (1개 선택)
    - 요금을 줄이려고
    - 함께 보는 사람 수가 달라져서
    - 화질이 지금만큼 필요하지 않아서
    - 더 좋은 화질이 필요해서
    - 시청 시간이 줄어서
    - 다른 OTT와 함께 쓰려고
    - 기타
2. 이전 요금제에서 가장 자주 쓴 혜택은 무엇인가요? (1개 선택)
    - 고화질 / 동시 시청 / 저장해서 보기 / 거의 쓰지 않음
""")
