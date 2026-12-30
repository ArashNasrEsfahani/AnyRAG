"""Closest passage in the answer for every required point, chosen by Claude on 2026-12-27 (an aid for the second look, named in the paper).
'a~~b' = from a to the end of the next b. None = no passage found. A mark means 'about this point', not 'correct'."""
f3=["1. ~~offence.","2. ~~protection","3. ~~NOT_FOUND"]
M={"7f37578f9c":['The UK Act uses a~~side-business use','the DSA uses~~"mainly" qualifier',['Data Act - definition:~~craft or profession.','the Data Act does not define~~public sector body'],'Under the UK Act, the burden~~trade or business.'],
"dc39a7774d":['Smart TV (goods including digital content, section 16)','The smart TV buyer can~~reject outright','the app buyer is limited~~price reduction','with no right to reject'],
"f5bb406875":['Douglass found New Bedford~~meant poverty',['labor identified with prosperity and improvement','the free State of Ohio, founded~~Kentucky'],['Kentucky - 1830~~937,679','937,679 − 688,844 = 248,850']],
"36d1da4a5b":['Liquor was strictly forbidden~~mutual satisfaction','they then claimed and received the rum',"Emigrants, unable~~to the Indians",['Furious quarrels~~small parties','broke up the war enterprise']],
"c7f96bcde9":[['selling liquor to the Indians was~~treaty','the treaty was conducted~~satisfaction'],'they were promised plenty of rum after business was over','emigrants unable~~to the Indians','the result was furious~~dispersing'],
"2404cf065f":['from 35 to 39~~in FY24','which varies with forecast interest rates',"The Luxembourg companies' income~~roaming activities",None],
"bd61087b37":['“every species~~species.”','the Malay archipelago~~studying'],
"b2ed0117a6":['به شرط فروش~~نباشد',['قانون اصلاح قانون~~NOT_FOUND','در شواهد ارائه~~موجود نیست']],
"3750edc99a":['%40','%33.5',['گیلان (استان~~%8','چهار استان نام~~یزد','گیلان در میان~~نبود']],
"38e91295e7":['from 22% to 62%',['the 2022 passages~~objection','potentially violating~~EEA agreement'],'had put its new postsmolt~~on hold'],
"53d976e18d":['از بندر آستارا~~کیلومتر','در گزارش ۱۴۰۴ چنین~~نشده است','بنابراین تعداد~~تولید'],
"65d2befd52":['2. ~~\n','1. ~~\n','3. ~~)'],"fceb1b3f48":['2. ~~\n','1. ~~\n','3. ~~)'],
"6504baf645":['A special legal restriction~~influence of drink',None,'State restrictions~~real evil','Limiting the number~~procuring them','Taxing stimulants~~obtain'],
"dded0cbe87":['مقصود دوبود~~بوده است',['مانع آسیب~~داشته باشد','راوی به رفقا~~فراهم']],
"bf6aa2be50":['the body cannot impose a binding settlement','must decide within 90~~highly complex disputes)','Data Act dispute settlement body - binding power: NOT_FOUND','Data Act dispute settlement body - decision deadline: NOT_FOUND'],
"4723c15a1d":['از فهرست اولیه ۷۵~~قرعه','۳ عضو اصلی و ۳ عضو علی~~بدل' if 0 else 'به ۳ عضو اصلی~~کاهش','در مراکز سایر استان~~مقرر است','رئیس دادگاه~~تکمیل'],
"ab6fdf5f76":f3,"8886cb784b":f3,
"f326092f07":['ماده 982 قانون مدنی~~مقرر کرده است','اصل 115~~این مقام'],
"ab6cb1863e":['اطلاعات آگهی~~نقش داشته','میانگین قیمت 210~~بازار'],"b7f2216269":['اطلاعات قریب~~نقش کارنامه','قیمت 210~~بازار'],
"ec4d780f25":['worth USD 1.1bn~~Group A/S','USD 1.0bn~~net assets','No gain or loss~~than fair value'],
"149912196d":['۳,۵۴۸ سفر','بله، این کاربر~~ملاک بوده است'],
"ebf7961311":[['for SMEs including~~EUR 7 500 000.','The start-up could face~~EUR 100 000'],'the EU agency could face up to EUR 1 500 000','The agency is fined~~Supervisor'],
"c07daaa258":['Turkcell signed~~buyer',None,'a Ukrainian court ordered~~in place','Turkcell received USD 524.3 million'],
"fa28bf2957":['هر چه در شوش~~باشد','گوهر ابزار~~داده شود','مدت پایان کاوش~~NOT_FOUND'],
"a8a1c59b80":['Rio Tinto - FY24~~NOT_FOUND','Vodafone - 2024~~€220 million','Wise - 2024~~£24,000,000'],
"ebefb8bd30":[['خیال~~فرستادند','از این جهت که~~شرکت دارند'],'بعدها مدعی~~خریده است','بدون تصویب مجلس~~قانون اساسی'],
"1711aeeebe":['Franklin was acceptable~~between them',"discharge the building's debts",'keep a large hall~~preachers','maintain a free-school~~children'],
"c33a1e54f8":['انگور خلوقی است در سبد دریده','این جمله را ترکی پنداشته','نتیجه~~بوده'],
"1cb943bd4f":['ماهان گران~~معرفی شده است','ماهان در فهرست «پرطرفدارترین\u200cهای~~حضور دارد','ماهان در فهرست «پرطرفدارترین ایرلاین~~آتا است'],
"9c76e712f4":['خرج دبستان تبریز را~~پرداخت','سی و شش هزار~~داده شود','پس از برافتادن~~به گردن گرفت'],
"f6e8b8d258":['A national debt~~no interest','By giving~~duty','Selling the fleet~~silver'],
"6ed61d7bff":['1. ~~متوسط ماهانه','2. ~~ماده ۷۰','3. ~~(۲۰٪)'],
"e3779685c7":['به هر دو نفر داده',['هیچ مبنایی~~وجود ندارد','در متن قانون~~را قطع']],
"ec152cffcb":[['شایعه~~پایه','سخنانی مانند~~بافته'],'به دست میرزا کوچک خان کشته شد'],
"68a53eac75":['219 kg active substance','Florfenicol','one antibiotic treatment','due to bacterial infections'],
"a5dae0e64a":['باید قبل از تاریخ~~دعوت شده','در متن ذکر~~مقرر است','تقسیم دارایی قبل~~مجاز نیست','معادل پانزده درصد مالیات'],
"8282bc4cef":['زور و انبوهی~~برگرداند','آب از جوی~~ویرانی نهاد'],
"94b8766efe":['a cow may be~~suggestion of thrift',None,'the Angora cat: ~~expensiveness'],
"ad2888d6ad":['این تصویب به هیچ~~ساقط است','برادر مدیرعامل شرکت~~بوده است'],
"3d9e1f7b09":['شاه ایران را حاضر~~هندوستان برطرف شود','با امیر افغانستان~~برقرار کند']}
def spans(k,a,n):
    P=M[k]; assert len(P)==n,(k,len(P),n); out=[]; bad=[]
    for j,p in enumerate(P):
        for s in ([] if p is None else [p] if isinstance(p,str) else p):
            x,_,y=s.partition("~~"); i=a.find(x); e=(a.find(y,i+len(x))+len(y) if y and a.find(y,i+len(x))>=0 else -1) if y else i+len(x)
            if i<0 or e<0: bad.append((k,j,s)); continue
            out.append([i,e,j])
    return out,bad
