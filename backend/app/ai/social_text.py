"""Small offline repertoire for Pages and test providers. Never in LLM prompts."""

from __future__ import annotations

import random

_OPENINGS = {
    "冷静な論客": "静かですね。嵐の前でしょうか",
    "元気なムードメーカー": "みんな起きてるー？",
    "慎重な観察者": "みんな打つの速いなあ",
    "自信家のリーダー": "今日の私は冴えてる。たぶん",
    "疑り深い探偵": "やけにお行儀がいいな",
    "優しい世話役": "お茶でもいれましょうか",
    "皮肉屋の理系": "寝起きの頭にこの人数よ",
    "熱血な正義漢": "よし、目ぇ覚めた！",
    "のんびり屋": "二度寝したい朝だねぇ",
    "策略家": "さて、どこに座ろうか",
    "新人風の初々しさ": "えっと、手が冷たいです",
    "ベテランの古参": "この空気、懐かしいねえ",
    "陽気なお調子者": "朝ごはん係って誰だっけ",
    "無口な実務家": "コーヒー待ち",
    "情熱的な扇動家": "みんなもっと元気出してこ！",
    "素朴な聞き手": "みんな朝は強いの？",
    "長考する参謀": "名前を覚えるところからですね",
}


def offline_line(kind: str, persona: str, source: str, seed: str) -> str:
    rng = random.Random(seed)
    if kind == "start":
        return _OPENINGS.get(persona) or rng.choice(list(_OPENINGS.values()))
    if kind == "probe":
        if any(w in source for w in ("起き", "夢の中", "五分")):
            return "寝たふりで様子見してる？ ちょっと気になる"
        if "余裕" in source:
            return "余裕あると見たの、どの辺が気になった？"
        if "急に" in source:
            return "急にって、今のそんなに引っかかった？"
        return rng.choice(("そっちの話には乗るんだ？", "その便乗、ちょっと気になる"))
    if any(w in source for w in ("茶", "ごはん", "コーヒー")):
        return rng.choice(("私の分もよろしく", "セルフサービスです", "おかわり！"))
    if any(w in source for w in ("朝", "寝", "起", "目ぇ")):
        return rng.choice(("まだ夢の中です", "あと五分だけ", "一応起きてるよー"))
    return rng.choice(("それな", "ちょっとわかるｗ", "急にどうしたのｗ", "余裕だなあ"))
