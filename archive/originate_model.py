import re
import time
import random
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, f1_score
import warnings
warnings.filterwarnings('ignore')
random.seed(42)

# 文本预处理函数
def preprocess_text(text):
    # 移除零宽空格等不可见字符
    text = re.sub(r'[\u200b\u200c\u200d\u200e\u200f\u202a\u202b\u202c\u202d\u202e]', '', text)
    # 同形异义字处理 - 将相似字符转换为标准字符
    homoglyph_map = {
        'а': 'a', 'ɑ': 'a',
        'е': 'e',
        'і': 'i', 'ɪ': 'i',
        'о': 'o',
        'υ': 'u', 'μ': 'u',
        'с': 'c',
        'ѕ': 's',
        'ʐ': 'z',
        'п': 'n',
        'м': 'm',
        'ω': 'w',
        'ӏ': 'l', 'I': 'l',
    }
    for char, replacement in homoglyph_map.items():
        text = text.replace(char, replacement)
    # 保留字母、数字和基本标点符号
    text = re.sub(r'[^a-zA-Z0-9\s.,!?;:\-()]', '', text)
    text = re.sub(r'\n{2,}', '', text)
    # 转换为小写
    text = text.lower()
    # 移除多余空格
    text = re.sub(r'\s+', ' ', text).strip()
    return text

# 11种对抗攻击函数

def alternative_spelling(text: str) -> str:
    # 按「英美式成对」分组，共5组（避免互逆替换覆盖）
    spelling_groups = [
        # 组1: sation ↔ zation
        [(r'(\w+)zation\b', lambda m: m.group(1) + 'sation'),
         (r'(\w+)sation\b', lambda m: m.group(1) + 'zation')],
        # 组2: log ↔ logue
        [(r'(\w+)log\b', lambda m: m.group(1) + 'logue'),
         (r'(\w+)logue\b', lambda m: m.group(1) + 'log')],
        # 组3: er ↔ re
        [(r'(\w+)er\b', lambda m: m.group(1) + 're'),
         (r'(\w+)re\b', lambda m: m.group(1) + 'er')],
        # 组4: our ↔ or
        [(r'(\w+)our\b', lambda m: m.group(1) + 'or'),
         (r'(\w+)or\b', lambda m: m.group(1) + 'our')],
        # 组5: se ↔ ze
        [(r'(\w+)ze\b', lambda m: m.group(1) + 'se'),
         (r'(\w+)se\b', lambda m: m.group(1) + 'ze')]
    ]
    patterns = []
    for group in spelling_groups:
        selected_pattern = random.choice(group)  # 随机选一
        patterns.append(selected_pattern)
        
    for pattern, repl in patterns:
        text = re.sub(pattern, repl, text, flags=re.IGNORECASE)
    return text

def article_deletion(text: str) -> str:
    # 使用正则表达式移除冠词，注意处理边界情况
    text = re.sub(r'\bthe\b\s*', '', text, flags=re.IGNORECASE)
    text = re.sub(r'\ba\b\s*', '', text, flags=re.IGNORECASE)
    text = re.sub(r'\ban\b\s*', '', text, flags=re.IGNORECASE)
    # 清理多余空格
    return re.sub(r'\s+', ' ', text).strip()

def insert_paragraphs(text: str) -> str:
    # 将句号、问号、感叹号后的空格替换为双换行符
    sentence_enders = ['. ', '! ', '? ']
    for ender in sentence_enders:
        text = text.replace(ender, f'{ender}\n\n')
    return text

def upper_lower_swap(text: str) -> str:
    """随机交换单词首字母的大小写"""
    words = text.split()
    for i, word in enumerate(words):
        if random.random() < 0.5:  # 50%的概率交换大小写
            if len(word) > 0:
                if word[0].islower():
                    words[i] = word[0].upper() + word[1:]
                else:
                    words[i] = word[0].lower() + word[1:]
    return ' '.join(words)

def zero_width_space_insertion(text: str) -> str:
    """在字符之间插入零宽度空格"""
    result = []
    for char in text:
        result.append(char)
        if random.random() < 0.2:  # 20%的概率插入零宽空格
            result.append('\u200b')
    return ''.join(result)

def whitespace_insertion(text: str) -> str:
    """在字符或单词间添加额外空格"""
    words = text.split()
    result = []
    for word in words:
        if random.random() < 0.2:  # 20%的概率在单词内部插入空格
            if len(word) > 1:
                pos = random.randint(1, len(word) - 1)
                result.append(word[:pos] + ' ' + word[pos:])
            else:
                result.append(word)
        else:
            result.append(word)
    # 在单词之间随机添加额外空格
    final_result = []
    for i, word in enumerate(result):
        final_result.append(word)
        if i < len(result) - 1 and random.random() < 0.8:  # 20%的概率单词间没有空格
            final_result.append(' ' * random.randint(1, 3))
    return ''.join(final_result)

def homoglyph_substitution(text: str) -> str:
    """将标准字符替换为视觉相似的非标准Unicode字符"""
    homoglyphs = {
        'a': ['а', 'ɑ'],  # 西里尔字母a, 拉丁字母alpha
        'e': ['е'],       # 西里尔字母e, 西里尔字母yo
        'i': ['і', 'ɪ'],  # 西里尔字母i, 拉丁字母iota
        'o': ['о'],       # 西里尔字母o
        'u': ['υ', 'μ'],  # 希腊字母upsilon, mu
        'c': ['с'],       # 西里尔字母s
        's': ['ѕ'],       # 西里尔字母s
        'z': ['ʐ'],       # 西里尔字母zh
        'n': ['п'],       # 西里尔字母p
        'm': ['м'],       # 西里尔字母m
        'w': ['ω'],       # 希腊字母omega
        'l': ['ӏ', 'I']        # 西里尔字母palochka
    }
    result = []
    for char in text:
        if char.lower() in homoglyphs and random.random() < 0.20:  # 20%的概率替换
            if char.isupper():
                result.append(random.choice(homoglyphs[char.lower()]).upper())
            else:
                result.append(random.choice(homoglyphs[char.lower()]))
        else:
            result.append(char)
    return ''.join(result)

def number_swap(text: str) -> str:
    """随机更改数字中的某一位数字"""
    def replace_digit(match):
        num_str = match.group(0)
        if len(num_str) > 1 and random.random() < 0.5:  # 50%的概率修改
            pos = random.randint(0, len(num_str) - 1)
            new_digit = str(random.randint(0, 9))
            return num_str[:pos] + new_digit + num_str[pos+1:]
        return num_str
    return re.sub(r'\d+', replace_digit, text)  # 针对每一个匹配到的数字串

def misspelling_insertion(text: str) -> str:
    """随机选择形近或音近字母/字母组合替换"""
    similar = {
        # 1. 单个字母替换（形近，补充双向+高频对）
        'a': ['d','o'],
        'b': ['p'],
        'B': ['8'],
        'c': ['k'], 
        'd': ['a'],
        'g': ['j', 'y'],
        'h': ['n'],       # 补充手写体形近
        'i': ['j', '1'],  # 补充1（数字形近）
        'j': ['g', 'i'],
        'k': ['c'],
        'l': ['1'],
        'm': ['n'],       # 补充形近
        'n': ['m', 'h'],  # 补充反向指向
        'o': ['a', '0'],       # 补充数字形近
        'p': ['b'],
        's': ['5'],
        'u': ['v'],
        'v': ['u', 'y'],
        'y': ['g', 'v'],
        'z': ['2'],  # 补充2（数字形近）
        '0': ['o'],       # 补充反向指向
        '1': ['l', 'i'],  # 补充反向指向
        '2': ['z'],       # 补充反向指向
        '5': ['s'],
        # 2. 字母组合替换（音近，修正逻辑+补全高频）
        'ea': ['e', 'a'],     # 保留（符合/iː/发音）
        'ee': ['e'],          # 保留（符合/iː/发音）
        'ie': ['i'],          # 保留（符合/aɪ/发音）
        'ou': ['o', 'ow'],    # 保留（符合/aʊ/发音）
        'ow': ['ou'],         # 保留（反向指向）
        'ai': ['a', 'ei'],    # 保留（符合/eɪ/发音）
        'ay': ['a'],          # 保留（符合/eɪ/发音）
        'au': ['aw'],         # 修正：au/aw发音均为/ɔː/，替换o不合理
        'aw': ['au'],         # 补充反向指向
        'oi': ['oy'],         # 保留（符合/ɔɪ/发音）
        'oy': ['oi'],         # 保留（反向指向）
        'er': ['ir', 'ur'],   # 修正：er/ir/ur均为/ɜː/，or发音/ɔː/，剔除or
        'ir': ['er', 'ur'],   # 补充反向指向
        'ur': ['er', 'ir'],   # 补充反向指向
        'or': ['aw'],         # 补充：or/aw发音均为/ɔː/
        'sh': ['s'],          # 保留（符合/ʃ/发音）
        'ch': ['c', 'k'],     # 补充k（ch在部分单词中发/k/，如school）
        'th': ['s', 'z'],    # 补充z（th有/θ/和/ð/两种发音，分别对应s/z）
        'ph': ['f'],          # 保留（符合/f/发音）
        'gh': ['f'],          # 保留（如enough中gh发/f/）
        'wh': ['w'],          # 保留（wh在美式英语中发/w/）
        'kn': ['n'],          # 保留（kn中k不发音）
        'gn': ['n'],          # 保留（gn中g不发音）
        'wr': ['r'],          # 保留（wr中w不发音）
        'oo': ['u'],          # 补充：oo发/uː/时可替换为u（如too→tu）
        'ck': ['k'],          # 补充：ck发/k/，可替换为k（如back→bak）
        'ss': ['s'],          # 补充：ss发/s/，可替换为s（如pass→pas）
    }
    words = text.split()
    for i, word in enumerate(words):
        if len(word) > 1 and random.random() < 0.2:        # 20%概率进行单词替换
            modified_word = list(word)  # 按单个字符拆分
            # 步骤1：优先替换字母组合
            available = [combo for combo in similar if combo in word and len(combo) == 2]  # 仅遍历字典的键
            if available:
                target = random.choice(available) # 随机选择
                replaced = random.choice(similar[target])
                pos = word.find(target)
                modified_word = modified_word[:pos] + list(replaced) + modified_word[pos + 2:]
            # 步骤2：如果没有替换组合，尝试替换单个字母
            else:
                available = [char for char in similar if char in word and len(char) == 1]
                if available:
                    target = random.choice(available)
                    replaced = random.choice(similar[target])
                    pos = word.find(target)
                    modified_word = modified_word[:pos] + list(replaced) + modified_word[pos + 1:]
            words[i] = ''.join(modified_word)
    return ' '.join(words)

def paraphrase_attack(text: str) -> str:
    """简单的释义攻击，基于规则替换一些短语"""
    paraphrases = {
        # 基础保留
        'a lot': 'many', 'a great deal': 'much', 'according to': 'based on',
        'additionally': 'also', 'although': 'even though', 'because': 'since',
        'but': 'however', 'finally': 'in conclusion', 'for example': 'such as',
        'furthermore': 'moreover', 'in order to': 'to', 'in addition': 'also',
        'it is important to': 'we should', 'nevertheless': 'however',
        'on the other hand': 'conversely', 'therefore': 'thus',
        'which means that': 'so',
        
        # 新增：因果关系
        'due to': 'owing to', 'as a result': 'consequently', 'as a result of': 'because of',
        'for the reason that': 'as', 'hence': 'therefore', 'on account of': 'because of',
        
        # 新增：转折/让步
        'despite': 'in spite of', 'yet': 'still', 'whereas': 'while',
        'even if': 'even though', 'in contrast': 'by contrast', 'nonetheless': 'nevertheless',
        
        # 新增：程度/频率
        'very': 'extremely', 'quite': 'fairly', 'often': 'frequently',
        'sometimes': 'occasionally', 'always': 'constantly', 'hardly': 'barely',
        
        # 新增：总结/强调
        'in summary': 'to sum up', 'in fact': 'as a matter of fact', 'clearly': 'obviously',
        'certainly': 'undoubtedly', 'above all': 'most importantly', 'in short': 'briefly',
        
        # 新增：举例/说明
        'for instance': 'for example', 'namely': 'that is', 'in other words': 'put simply',
        'such that': 'so that', 'like': 'such as',
        
        # 新增：对比/比较
        'similarly': 'likewise', 'in the same way': 'equally', 'compared to': 'in comparison with',
        'rather than': 'instead of', 'more than': 'over', 'less than': 'under',
        
        # 新增：时间/顺序
        'firstly': 'first of all', 'secondly': 'in the second place', 'meanwhile': 'at the same time',
        'subsequently': 'later', 'eventually': 'ultimately', 'initially': 'at first',
        
        # 新增：数量/范围
        'a number of': 'several', 'most': 'the majority of', 'some': 'a few',
        'all': 'entirely', 'none': 'no', 'a few': 'a small number of',
        
        # 新增：可能性
        'possibly': 'potentially', 'probably': 'likely', 'may': 'might',
        'can': 'could', 'must': 'have to', 'should': 'ought to',
        
        # 新增：学术/分析类（适配模型评价、数据分析场景）
        'accuracy': 'precision', 'epoch': 'training round',
        'overfitting': 'over-fitting', 'ability': 'capability',
        'loss': 'error value', 'performance': 'effectiveness', 'converge': 'level off',
        'improve': 'enhance', 'decline': 'decrease', 'increase': 'rise',
        'core indicator': 'key metric', 'generalization': 'generalisation',
        'show': 'demonstrate', 'indicate': 'suggest', 'prove': 'verify'
    }
    
    # 优化替换逻辑：按短语长度从长到短替换（避免短短语覆盖长短语，如先替换"F1-weighted"再替换"weighted"）
    sorted_phrases = sorted(paraphrases.keys(), key=lambda x: len(x), reverse=True)
    for phrase in sorted_phrases:
        if phrase in text:
            text = text.replace(phrase, paraphrases[phrase])
    return text

def synonym_swap(text: str) -> str:
    """同义词替换攻击（通用日常词汇，无学术专业词汇）"""
    # 补充海量通用日常同义词，覆盖描述、动作、情感、状态等场景
    synonyms = {
        # 基础保留
        'good': ['great', 'excellent', 'wonderful', 'fine', 'superb', 'stellar'],
        'bad': ['poor', 'terrible', 'awful', 'horrible', 'dreadful', 'lousy'],
        'big': ['large', 'huge', 'enormous', 'gigantic', 'massive', 'immense'],
        'small': ['little', 'tiny', 'minuscule', 'petite', 'microscopic', 'compact'],
        'happy': ['glad', 'joyful', 'content', 'cheerful', 'ecstatic', 'elated'],
        'sad': ['unhappy', 'depressed', 'miserable', 'sorrowful', 'gloomy', 'despondent'],
        'fast': ['quick', 'swift', 'speedy', 'rapid', 'hasty', 'brisk'],
        'slow': ['leisurely', 'gradual', 'sluggish', 'tedious', 'snail-paced', 'unhurried'],
        'strong': ['powerful', 'robust', 'vigorous', 'sturdy', 'tough', 'muscular'],
        'weak': ['feeble', 'frail', 'delicate', 'fragile', 'anemic', 'wimpy'],
        'important': ['significant', 'crucial', 'vital', 'essential', 'paramount', 'key'],
        'interesting': ['fascinating', 'engaging', 'captivating', 'intriguing', 'absorbing', 'enthralling'],
        'difficult': ['challenging', 'hard', 'complicated', 'tricky', 'arduous', 'demanding'],
        'easy': ['simple', 'straightforward', 'effortless', 'painless', 'uncomplicated', 'manageable'],
        'many': ['numerous', 'countless', 'multiple', 'plenty', 'myriad', 'several'],
        'few': ['limited', 'scarce', 'sparse', 'meager', 'scanty', 'handful'],
        'high': ['tall', 'lofty', 'elevated', 'sky-high', 'soaring', 'towering'],
        'low': ['short', 'small', 'tiny', 'shallow', 'diminutive', 'stunted'],
        # 新增：动作类
        'walk': ['stroll', 'amble', 'saunter', 'trudge', 'wander', 'march'],
        'run': ['sprint', 'dash', 'jog', 'race', 'hurry', 'gallop'],
        'eat': ['consume', 'devour', 'ingest', 'munch', 'nibble', 'feast on'],
        'drink': ['sip', 'gulp', 'swallow', 'quaff', 'imbibe', 'down'],
        'say': ['speak', 'state', 'utter', 'declare', 'remark', 'mention'],
        'do': ['perform', 'accomplish', 'execute', 'complete', 'undertake', 'carry out'],
        'see': ['view', 'observe', 'notice', 'perceive', 'spot', 'detect'],
        'hear': ['listen to', 'perceive', 'catch', 'overhear', 'discern', 'pick up'],
        'go': ['proceed', 'travel', 'head', 'move', 'depart', 'journey'],
        'come': ['arrive', 'approach', 'enter', 'show up', 'turn up', 'appear'],
        # 新增：情感/态度类
        'angry': ['furious', 'irritated', 'annoyed', 'enraged', 'livid', 'resentful'],
        'scared': ['afraid', 'frightened', 'terrified', 'petrified', 'panicked', 'nervous'],
        'excited': ['thrilled', 'eager', 'enthusiastic', 'animated', 'buzzing', 'psyched'],
        'bored': ['uninterested', 'tedious', 'weary', 'dull', 'monotonous', 'apathetic'],
        'proud': ['pleased', 'satisfied', 'honored', 'delighted', 'gratified', 'contented'],
        'ashamed': ['embarrassed', 'guilty', 'humiliated', 'mortified', 'chagrined', 'remorseful'],
        # 新增：描述类（程度/属性）
        'hot': ['warm', 'boiling', 'scorching', 'sweltering', 'heated', 'torrid'],
        'cold': ['chilly', 'freezing', 'icy', 'frigid', 'nippy', 'cool'],
        'bright': ['shiny', 'radiant', 'luminous', 'glowing', 'vivid', 'brilliant'],
        'dark': ['dim', 'gloomy', 'shadowy', 'black', 'murky', 'dusky'],
        'clean': ['tidy', 'spotless', 'pristine', 'immaculate', 'sanitary', 'neat'],
        'dirty': ['messy', 'filthy', 'grimy', 'sullied', 'unclean', 'stained'],
        'new': ['fresh', 'brand-new', 'novel', 'recent', 'modern', 'unused'],
        'old': ['ancient', 'vintage', 'aged', 'antique', 'worn', 'elderly'],
        # 新增：数量/频率
        'often': ['frequently', 'regularly', 'habitually', 'repeatedly', 'consistently'],
        'rarely': ['seldom', 'infrequently', 'barely', 'hardly ever', 'occasionally'],
        'always': ['constantly', 'perpetually', 'invariably', 'forever', 'continually'],
        'never': ['not ever', 'at no time', 'under no circumstances', 'nowhere near'],
        # 新增：评价类
        'beautiful': ['gorgeous', 'stunning', 'lovely', 'attractive', 'pretty', 'breathtaking'],
        'ugly': ['unsightly', 'hideous', 'unattractive', 'repulsive', 'grotesque', 'homely'],
        'smart': ['intelligent', 'clever', 'bright', 'sharp', 'wise', 'astute'],
        'stupid': ['foolish', 'idiotic', 'silly', 'dim-witted', 'mindless', 'unintelligent']
    }
    # 拆分文本为「单词+标点」的独立单元，避免标点粘连
    def split_word_and_punct(text):
        # 匹配 单词/数字 | 标点 | 空格，并拆分
        return re.findall(r'\w+|[^\w\s]|\s+', text)
    tokens = split_word_and_punct(text)
    
    for i, token in enumerate(tokens):
        if not token.isalpha():        # 过滤标点/空格
            continue        
        original_lower = token.lower()
        if original_lower in synonyms and random.random() < 0.5:  # 50%概率替换
            synonym_choice = random.choice(synonyms[original_lower])
            tokens[i] = synonym_choice
    return ''.join(tokens)


# 攻击函数列表和对应的比例
attack_functions = [
    (alternative_spelling, 0.2),    
    (article_deletion, 0.1), 
    (insert_paragraphs, 0.0),         # 插入换行符攻击
    (upper_lower_swap, 0.0),          
    (zero_width_space_insertion, 0.0), # 零宽空格攻击
    (whitespace_insertion, 0.1),
    (homoglyph_substitution, 0.0),     # 同形异义攻击
    (number_swap, 0.1),              
    (misspelling_insertion, 0.2),   
    (paraphrase_attack, 0.2),      
    (synonym_swap, 0.1)               # 同义词替换攻击
]

def apply_adversarial_attacks(text: str) -> str:
    # 根据攻击比例随机选择攻击
    attack_func = random.choices(
        [af[0] for af in attack_functions],
        weights=[af[1] for af in attack_functions],
        k=1
    )[0]
    return attack_func(text)

def adversarial_attack_augment(data: pd.DataFrame, attack_rate: float = 0.5) -> pd.DataFrame:
    augmented_data = data.copy()
    # 随机选择要攻击的数据样本，比例不低于0.5
    attack_indices = random.sample(range(len(augmented_data)), int(len(augmented_data) * attack_rate))
    for idx in attack_indices:
        augmented_data.at[idx, 'text'] = apply_adversarial_attacks(augmented_data.at[idx, 'text'])
    return augmented_data


# 加载数据
train_data = pd.read_csv("train_dataset.csv")
train_attack_data = pd.read_csv("train_attack_data.csv")
test_data = pd.read_csv("test_dataset.csv")
start = time.time()
train_data = adversarial_attack_augment(train_data, attack_rate=0.0)
time_use = time.time() - start
print(f"文本攻击用时：{time_use:.2f}秒")
# 合并训练数据
combined_train = pd.concat([train_data[['text', 'label']], train_attack_data[['text', 'label']]], ignore_index=True)
combined_train['text'] = combined_train['text'].fillna('').astype(str)
test_data['text'] = test_data['text'].fillna('').astype(str)
# 应用文本预处理
combined_train['text'] = combined_train['text'].apply(preprocess_text)
combined_train = combined_train[combined_train["text"] != ""].reset_index(drop=True)
test_data['text'] = test_data['text'].apply(preprocess_text)
print(f"处理后训练集大小: {len(combined_train)}")
print(f"测试集大小: {len(test_data)}")
print(f"标签分布: {combined_train['label'].value_counts()}")


# 特征提取 - 使用TF-IDF向量化
vectorizer = TfidfVectorizer(
    max_features=1500,    # 减少特征数量，避免过拟合
    ngram_range=(1, 2),   # 使用二元组特征
    min_df=3,             # 过滤低频词
    max_df=0.9,           # 过滤高频词
    sublinear_tf=True,    # 使用 1+log(tf) 平滑
    use_idf=True,         # 启用IDF权重
    stop_words='english', # 添加英文停用词
    analyzer='word',      # 按单词分析
    norm='l2'
)

# 特征提取
X_train_tfidf = vectorizer.fit_transform(combined_train['text'])
y_train = combined_train['label'].values
X_test_tfidf = vectorizer.transform(test_data['text'])
# 额外增加特征
X_train_combined = X_train_tfidf
X_test_combined = X_test_tfidf

# 优化的LightGBM模型参数
base_params = {
    'boosting_type': 'dart',   # dart提升器-有效减少过拟合
    'objective': 'multiclass',
    'num_class': 4,
    'num_leaves': 60,          # 叶节点
    'max_depth': 9,            # 最大深度
    'learning_rate': 0.04,     # 学习率
    'n_estimators': 350,       # 树的数量/迭代次数
    'min_child_samples': 100,  # 最小子样本数
    'min_split_gain': 0.01,    # 分裂阈值
    'path_smooth': 0.1,        # 平滑叶节点输出
    'reg_alpha': 0.1,          # L1正则化
    'reg_lambda': 2,         # L2正则化
    'subsample': 0.6,          # 样本采样
    'colsample_bytree': 0.4,   # 特征采样
    'bagging_freq': 3,         # 每n轮子采样一次
    'drop_rate': 0.1,          # 随机丢弃树
    'skip_drop': 0.5, 
    'is_unbalance': True,   
    'metric': 'multi_logloss',
    'random_state': 42,
    'bagging_seed': 42,
    'feature_fraction_seed': 42,
    'n_jobs': -1,
    'verbose': -1
}

# 初始化5折交叉验证相关变量
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)  # 分层KFold，保证标签分布均衡
fold_scores = []  # 存储每折的验证加权F1
test_pred_probs = []  # 存储每折模型对测试集的预测概率
total_train_time = 0  # 累计训练时间

# 遍历每折进行训练和评估
for fold, (train_idx, val_idx) in enumerate(skf.split(X_train_tfidf, y_train), 1):
    print(f"==================== 第 {fold} 折 ====================")
    # 划分当前折的训练/验证数据
    X_fold_train = X_train_combined[train_idx]
    y_fold_train = y_train[train_idx]
    X_fold_val = X_train_combined[val_idx]
    y_fold_val = y_train[val_idx]
    
    # 构建LightGBM数据集
    fold_train_data = lgb.Dataset(X_fold_train, label=y_fold_train)
    fold_val_data = lgb.Dataset(X_fold_val, label=y_fold_val, reference=fold_train_data)
    
    # 训练当前折模型并计时
    start = time.time()
    fold_model = lgb.train(
        base_params, fold_train_data, valid_sets=[fold_val_data],
        callbacks=[lgb.log_evaluation(100)  # 每100轮输出日志
        ]
    )
    fold_time = time.time() - start
    total_train_time += fold_time
    # 评估当前折训练集性能
    y_fold_train_pred = np.argmax(fold_model.predict(X_fold_train), axis=1)
    train_accuracy = f1_score(y_fold_train, y_fold_train_pred, average='weighted')
    print(f"第 {fold} 折训练集加权F1: {train_accuracy:.4f}")
    # 评估当前折验证集性能
    y_fold_pred = np.argmax(fold_model.predict(X_fold_val), axis=1)
    fold_accuracy = f1_score(y_fold_val, y_fold_pred, average='weighted')
    fold_scores.append(fold_accuracy)
    print(f"第 {fold} 折验证集加权F1: {fold_accuracy:.4f}")
    print(f"第 {fold} 折训练用时: {fold_time:.2f}秒")
    
    test_fold_pred = fold_model.predict(X_test_combined.toarray())  # 测试集预测概率
    test_pred_probs.append(test_fold_pred)


# 输出交叉验证整体结果
print(f"平均验证加权F1: {np.mean(fold_scores):.4f} ± {np.std(fold_scores):.4f}")
print(f"总训练用时：{total_train_time:.2f}秒")

# 集成测试集预测结果（多折概率平均）
test_pred_avg = np.mean(test_pred_probs, axis=0)  # 对每折预测概率取平均
y_test_pred = np.argmax(test_pred_avg, axis=1)

# 生成提交文件
submission = pd.DataFrame({
    "ID": test_data["ID"],
    "pred_label": y_test_pred
})
submission.to_csv(f"submission_DART-{np.mean(y_test_pred):.3f}.csv", index=False)
print(f"提交文件已生成: submission_DART-{np.mean(y_test_pred):.3f}.csv")
