"""Apply the two checkers' round-1 decisions (human_check/round1_results.json) to final/ -> final_v2/. No system was run."""
import json, glob, hashlib, collections, sys
from pathlib import Path
H=Path(__file__).resolve().parent; EX=H.parents[1]/"corpus/extracted"
raw=(H/"final/questions.jsonl").read_bytes(); rows=[json.loads(l) for l in raw.decode("utf-8").splitlines()]
R=json.loads((H/"human_check/round1_results.json").read_text(encoding="utf-8")); assert R["questions_sha256"]==hashlib.sha256(raw).hexdigest()
V={k:v["verdict"] for k,v in R["results"].items()}; assert set(V)=={r["id"] for r in rows}
pool={}
for f in glob.glob(str(H/"review/*reviewed.jsonl")):
    for l in open(f,encoding="utf-8"):
        if l.strip(): x=json.loads(l); pool[x["id"]]=x
Q={r["id"]:r for r in rows}; fixed=set()
def fix(i,**k):
    assert V[i]=="fix",i; Q[i].update(k); fixed.add(i)
    used={x for b in Q[i]["bundles"] for x in b}; ids={r["id"] for r in Q[i]["requirements"]}
    Q[i]["evidence"]=[dict(e,supports=[s for s in e["supports"] if s in ids]) for e in Q[i]["evidence"] if e["id"] in used]
rq=lambda *t:[{"id":"R%d"%n,"text":x} for n,x in enumerate(t,1)]
i="V3-BOOK-fa-T3-010"
fix(i,question="کسروی در تاریخچهٔ شیر و خورشید تنها یک شاعر را می‌شناسد که از این نشان در شعر یاد کرده است. به گواهی کتاب بهار، نام کامل و لقب این شاعر چه بود، چه نسبتی با بهار داشت و در چه سالی درگذشت؟",
 question_gloss_en="In his history of the Lion and Sun Kasravi knows of only one poet who mentioned the emblem in verse. According to Bahar's book, what were the poet's full name and title, how was the poet related to Bahar, and in what year did the poet die?",
 expected_answer="میرزا محمدکاظم صبوری، ملک‌الشعرا، پدر بهار؛ درگذشت: ۱۳۲۲ قمری.",expected_answer_gloss_en="Mirza Mohammad Kazem Saburi, Malek al-Shoara, Bahar's father; died 1322 AH.",answer_format="list",
 requirements=rq("میرزا محمدکاظم صبوری، ملک‌الشعرا","پدر بهار","۱۳۲۲ قمری"))
Q[i]["evidence"]=[dict(e,supports=["R1"] if e["id"]=="E1" else ["R1","R2","R3"]) for e in Q[i]["evidence"]]
fix("V3-RPT-fa-T3-010",question="پرهزینه‌ترین کلیدواژهٔ تبلیغات در جستجوی کافه‌بازار در سال ۱۴۰۰ به کدام محصول یک شرکت گردشگری مربوط بود، و میانگین قیمت همان محصول در آن سال چقدر بود؟",
 question_gloss_en="The most expensive keyword in Cafe Bazaar search ads in 1400 referred to which product of a travel company, and what was that product's average price that year?",
 expected_answer="کلیدواژهٔ «علی بابا قطار»، یعنی بلیت قطار علی‌بابا؛ میانگین قیمت آن در ۱۴۰۰ برابر ۱٬۵۴۶٬۷۷۵ ریال بود.",expected_answer_gloss_en="The keyword \"Alibaba train\", i.e. Alibaba's train tickets; the 1400 average price was 1,546,775 rials.",
 requirements=rq("The keyword is \"علی بابا قطار\", i.e. Alibaba train tickets.","The average 1400 price was 1,546,775 rials."),traps=["entity_bridge","exact_token"])
fix("V3-RPT-fa-T3-017",expected_answer="۱۴۰۱: اطلاعات آگهی‌های آنلاین (نزدیک به ۴ میلیون آگهی فروش) و معاملات انجام‌شده توسط کارنامه. ۱۴۰۲: میانگین قیمت ۲۱۰ برند و مدل از خودروهای صفر موجود در بازار.")
fix("V3-LAW-fa-T3-022",question="اصلاحیهٔ ۱۳۵۱ قانون مالیات‌های مستقیم شرط معافیت مالیاتی سازندگان خانه را نسبت به متن ۱۳۴۵ چگونه تغییر داد؟",
 question_gloss_en="How did the 1351 amendment of the Direct Taxes Act change the condition for the tax exemption of house builders, compared with the 1345 text?",
 expected_answer="در متن ۱۳۴۵ خانه‌ها باید به اقساط بلندمدت (دست‌کم ده‌ساله) فروخته می‌شدند؛ از ۱۳۵۱ معیار این شد که واحد ارزان‌قیمت یا متوسط‌قیمت باشد.",
 expected_answer_gloss_en="Under the 1345 text homes had to be sold in long-term instalments (at least ten years); from 1351 the criterion was that the unit be low-priced or medium-priced.",
 requirements=rq("۱۳۴۵: فروش به اقساط بلندمدت، دست‌کم ده‌ساله","۱۳۵۱: ارزان‌قیمت یا متوسط‌قیمت بودن واحد"),traps=["version_change","restated_or_restricted"])
fix("V3-LAW-fa-T3-017",question="مهلت اعتراض به پرداخت نشدن برات در قانون تجارت ۱۳۰۳ و قانون تجارت ۱۳۱۱ چه تفاوتی دارد؟",
 question_gloss_en="How does the time limit for protesting the non-payment of a bill of exchange differ between the 1303 and the 1311 Commercial Codes?",
 expected_answer="۱۳۰۳: فردای روز وعده. ۱۳۱۱: ظرف ده روز از تاریخ وعده.",expected_answer_gloss_en="1303: the day after the due date. 1311: within ten days of the due date.",
 requirements=rq("۱۳۰۳: فردای روز وعده","۱۳۱۱: ده روز از تاریخ وعده"))
Q["V3-LAW-fa-T3-017"]["evidence"]=[dict(e,supports=["R1"] if "1303" in e["doc"] else ["R2"]) for e in Q["V3-LAW-fa-T3-017"]["evidence"]]
i="V3-LAW-en-T2-020"; Q[i]["bundles"]=[["E4","E5","E6","E7","E8"]]
fix(i,question="Does releasing a general-purpose AI model as open source always free its developer from the EU AI Act's duties to keep technical documentation and to appoint an EU representative?",
 expected_answer="No. Open-source release normally removes both duties, but not for general-purpose AI models with systemic risk.",
 requirements=[{"id":"R2","text":"The open-source exemption from technical documentation does not cover models with systemic risk"},{"id":"R3","text":"The open-source exemption from appointing an authorised representative does not cover them either"}],
 tier_reason="The two exemptions and their limits stand in two different articles.")
assert fixed=={k for k,v in V.items() if v=="fix"}
def new(i,cell,tier,q,g,a,ag,fmt,req,ev,traps,why,intr,grp):
    lang=cell[-2:]
    return {"id":i,"pool_id":cell,"language":lang,"domain":cell[:-3],"tier":tier,"traps":traps,"question":q,"question_gloss_en":g,"expected_answer":a,"expected_answer_gloss_en":ag,"answer_format":fmt,"requirements":rq(*req),
      "evidence":[{"id":"E%d"%n,"doc":d,"quote":t,"supports":s} for n,(d,t,s) in enumerate(ev,1)],"bundles":[["E%d"%n for n in range(1,len(ev)+1)]] if ev else [],"tier_reason":why,"why_interesting":intr,"source_group":grp}
C03,C11,CV,CN=["law_fa/wikisource_"+x+"_fa" for x in("commercial-code-1303","commercial-code-1311","civil-code","constitution-1368")]
s18=pool["V3-LAW-en-T2-018"]; s18["evidence"].append({"id":"E8","doc":"law_en/eurlex-32024R1689_ai-act_en","supports":["R2"],"quote":"In any case, AI systems used in high-risk use-cases listed in an annex to this Regulation should be considered to pose significant risks of harm to the health, safety or fundamental rights if the AI system implies profiling within the meaning of Article 4, point (4) of Regulation (EU) 2016/679"})
s18["bundles"].append(["E1","E7","E2","E8"])
REP={"V3-LAW-en-T2-003":s18,"V3-LAW-en-T3-005":pool["V3-LAW-en-T3-013"],
"V3-LAW-en-T3-008":new("V3-LAW-en-T3-101","LAW-en","T3","Do small companies escape the extra duties for online platforms in the EU Digital Services Act and the duties to share data from connected products in the Data Act?",None,
 "In principle yes, under both laws: each exempts micro and small enterprises. But a small platform designated as a very large online platform must still comply with the Digital Services Act, and under the Data Act the exemption is lost if the firm has a larger partner or linked enterprise or works as a subcontractor.",None,"comparison",
 ["Digital Services Act: micro and small enterprises are exempt, unless designated as a very large online platform","Data Act: micro and small enterprises are exempt, unless they have a larger partner or linked enterprise or are subcontracted"],
 [("law_en/eurlex-32022R2065_dsa_en","1. This Section, with the exception of Article 24(3) thereof, shall not apply to providers of online platforms that qualify as micro or small enterprises as defined in Recommendation 2003/361/EC.",["R1"]),
  ("law_en/eurlex-32022R2065_dsa_en","2. By derogation from paragraph 1 of this Article, this Section shall apply to providers of online platforms that have been designated as very large online platforms in accordance with Article 33, irrespective of whether they qualify as micro or small enterprises.",["R1"]),
  ("law_en/eurlex-32023R2854_data-act_en","1. The obligations of this Chapter shall not apply to data generated through the use of connected products manufactured or designed or related services provided by a microenterprise or a small enterprise, provided that that enterprise does not have a partner enterprise or a linked enterprise within the meaning of Article 3 of the Annex to Recommendation 2003/361/EC that does not qualify as a microenterprise or a small enterprise and where the microenterprise and small enterprise is not subcontracted to manufacture or design a connected product or to provide a related service.",["R2"])],
 ["exception","near_duplicate"],"Each exemption is only in its own law.","Being small helps under both laws, but it is lost in different ways.","Digital Services Act"),
"V3-LAW-fa-T3-023":new("V3-LAW-fa-T3-101","LAW-fa","T3","حداقل تعداد شرکا در شرکت سهامی در قانون تجارت ۱۳۰۳ چند نفر بود و در اصلاحات بعدی قانون تجارت ۱۳۱۱ چند نفر است؟","What was the minimum number of partners in a joint-stock company under the 1303 Commercial Code, and what is it in the later amendments to the 1311 Code?",
 "۱۳۰۳: پنج نفر. در اصلاحات قانون ۱۳۱۱: سه نفر.","1303: five. In the amendments to the 1311 Code: three.","comparison",["۱۳۰۳: پنج نفر","اصلاحات قانون ۱۳۱۱: سه نفر"],
 [(C03,"ماده 27 - برای این که شرکت سهامی تشکیل شود لااقل وجود پنج نفر شریک لازم است.",["R1"]),(C11,"در شرکت سهامی تعداد شرکا نباید از سه نفر کمتر باشد.",["R2"])],["version_change","near_duplicate"],"Each number is only in its own code.","The later code still has a five, but for the board of a public company.","C03-27+C11-3"),
"V3-LAW-fa-T3-024":new("V3-LAW-fa-T3-102","LAW-fa","T3","آیا کسی که بعداً تابعیت ایران را گرفته است می‌تواند رئیس‌جمهور شود؟ قانون مدنی و قانون اساسی هرکدام در این باره چه می‌گویند؟","Can someone who acquired Iranian nationality later become president? What does each of the Civil Code and the Constitution say about this?",
 "خیر. قانون مدنی کسانی را که تابعیت ایران را تحصیل کرده‌اند از رسیدن به ریاست‌جمهوری منع می‌کند و قانون اساسی شرط می‌کند که رئیس‌جمهور ایرانی‌الاصل و تابع ایران باشد.","No. The Civil Code bars people who acquired Iranian nationality from the presidency, and the Constitution requires the president to be of Iranian origin and an Iranian national.","explanation",
 ["قانون مدنی: دارندهٔ تابعیت اکتسابی نمی‌تواند رئیس‌جمهور شود","قانون اساسی: رئیس‌جمهور باید ایرانی‌الاصل و تابع ایران باشد"],
 [(CV,"اشخاصی که تحصیل تابعیت ایرانی نموده یا بنمایند از کلیه‌ی حقوقی که برای ایرانیان مقرر است بهره‌مند می‌شوند لیکن نمی‌توانند به مقامات ذیل نائل گردند:\n\n1- ریاست جمهوری و معاونین او",["R1"]),
  (CN,"رئیس‌جمهور باید از میان رجال مذهبی و سیاسی که واجد شرایط زیر باشند انتخاب گردد:\n\nایرانی‌الاصل، تابع ایران، مدیر و مدبر، دارای حسن سابقه و امانت و تقوی، مؤمن و معتقد به مبانی جمهوری اسلامی ایران و مذهب رسمی کشور.",["R2"])],
 ["restated_or_restricted","paraphrase_gap"],"The question asks for the rule of each law, and each stands only in its own text.","One law states a ban, the other a condition; both lead to the same result.","CV-982+CN-115"),
"V3-RPT-en-AB-001":pool["V3-RPT-en-AB-003"],"V3-RPT-fa-T1-009":pool["V3-RPT-fa-T1-008"],
"V3-BOOK-fa-AB-004":new("V3-BOOK-fa-AB-101","BOOK-fa","AB","شیخ مهدی، پسر مشروطه‌خواه حاجی شیخ فضل‌الله نوری، پس از گرفتاری در باغشاه چه سرنوشتی پیدا کرد؟","What became of Sheikh Mahdi, the pro-constitution son of Haji Sheikh Fazlollah Nuri, after his captivity in Baghshah?",
 "در کتاب‌های این مجموعه پاسخی برای این پرسش نیست.","The books in this pool do not answer this question.","abstain",[],[],["false_premise_near_miss"],
 "کسروی می‌گوید از سرگذشت او آگاهی ندارد، جز این‌که در میان گرفتاران باغشاه بود. جستجو در هر ۹ سند: شیخ مهدی، شیخ‌مهدی، میرزا مهدی، و پسر/فرزند همراه با فضل‌الله؛ چیزی دربارهٔ پس از باغشاه یافت نشد.","The historian says outright that he does not know.","sheikh-mahdi")}
assert set(REP)=={k for k,v in V.items() if v=="reject"}
out,changed=[],[]
for r in rows:
    n=REP.get(r["id"],r); out.append(n)
    if n is not r or r["id"] in fixed: changed.append(n["id"])
assert len({r["id"] for r in out})==324 and collections.Counter((r["pool_id"],r["tier"]) for r in out)==collections.Counter((r["pool_id"],r["tier"]) for r in map(json.loads,raw.decode("utf-8").splitlines()))
T={}
for r in out:
    ev={e["id"]:e for e in r["evidence"]}; req={x["id"] for x in r["requirements"]}
    for e in r["evidence"]:
        t=T.setdefault(e["doc"],(EX/e["doc"]/"document.md").read_text(encoding="utf-8")); assert e["quote"] in t,(r["id"],e["id"])
    for b in r["bundles"]:
        assert req<={s for x in b for s in ev[x]["supports"]},(r["id"],"bundle"); assert (len({ev[x]["doc"] for x in b})>1)==(r["tier"]=="T3"),(r["id"],"docs")
    assert bool(r["bundles"])==(r["tier"]!="AB")
f=H/"final_v2"; f.mkdir(exist_ok=True)
if (f/"questions.jsonl").exists() and "--force" not in sys.argv: sys.exit("final_v2 exists")
(f/"questions.jsonl").write_text("".join(json.dumps(r,ensure_ascii=False)+"\n" for r in out),encoding="utf-8",newline="\n")
(f/"changed.json").write_text(json.dumps(changed,indent=1),encoding="utf-8")
print(len(out),len(changed),changed,hashlib.sha256((f/"questions.jsonl").read_bytes()).hexdigest())
