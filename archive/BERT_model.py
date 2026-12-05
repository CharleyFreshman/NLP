import os
import re
import time
import torch
import random
import numpy as np
import pandas as pd
from torch.utils.data import Dataset
from sklearn.metrics import accuracy_score, f1_score
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from transformers import AutoModelForSequenceClassification, AutoTokenizer, Trainer, TrainingArguments
from transformers import AutoConfig, pipeline, EarlyStoppingCallback, AutoModel
import warnings
warnings.filterwarnings('ignore')
random.seed(42)
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["TRANSFORMERS_CACHE"] = "/kaggle/working/hf_cache"
os.makedirs(os.environ["TRANSFORMERS_CACHE"], exist_ok=True)

# 以下11种对抗攻击函数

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
        selected_pattern = random.choice(group)  # 随机择一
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
    def replaced_digit(match):
        num_str = match.group(0)
        if len(num_str) > 1 and random.random() < 0.5:  # 50%的概率修改
            pos = random.randint(0, len(num_str) - 1)
            new_digit = str(random.randint(0, 9))
            return num_str[:pos] + new_digit + num_str[pos+1:]
        return num_str
    return re.sub(r'\d+', replaced_digit, text)  # 针对每一个匹配到的数字串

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
        'h': ['n'],
        'i': ['j', '1'], 
        'j': ['g', 'i'],
        'k': ['c'],
        'l': ['1'],
        'm': ['n'],
        'n': ['m', 'h'],
        'o': ['a', '0'], 
        'p': ['b'],
        's': ['5'],
        'u': ['v'],
        'v': ['u', 'y'],
        'y': ['g', 'v'],
        'z': ['2'], 
        '0': ['o'],
        '1': ['l', 'i'],
        '2': ['z'], 
        '5': ['s'],
        '8': ['B'],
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
    # 优化替换逻辑：按短语长度从长到短替换
    sorted_phrases = sorted(paraphrases.keys(), key=lambda x: len(x), reverse=True)
    for phrase in sorted_phrases:
        if phrase in text:
            text = text.replace(phrase, paraphrases[phrase])
    return text

def synonym_swap(text: str) -> str:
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
    def split_word_and_punct(text):    # 优化1：拆分文本为「单词+标点」的独立单元，避免标点粘连
        return re.findall(r'\w+|[^\w\s]', text)        # 匹配单词/数字和标点，拆分出独立单元

    tokens = split_word_and_punct(text)
    
    for i, token in enumerate(tokens):
        # 过滤纯标点/空字符
        if not token.isalpha():
            continue        
        original_lower = token.lower()
        if original_lower in synonyms and random.random() < 0.5:  # 50%概率替换
            synonym_choice = random.choice(synonyms[original_lower])
            tokens[i] = synonym_choice
    return ''.join(tokens)    # 优化2：拼接tokens，还原文本格式（单词+标点正确衔接）

# # DIPPER Paraphraser 攻击函数生成高质量释义
# try:
#     device = 0 if torch.cuda.is_available() else -1
    
#     from huggingface_hub import login
#     login(token=os.environ.get("HF_TOKEN", ""))
    
#     model_name = "kalpeshk2011/dipper-paraphraser-xxl"
#     tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
#     dipper_model = AutoModelForSeq2SeqLM.from_pretrained(
#         model_name,
#         torch_dtype=torch.float16,
#         device_map=device,
#         low_cpu_mem_usage=True  # 适配P100显存，减少内存占用
#     )
#     print("DIPPER模型加载成功！")
    
# except Exception as e:
    dipper_model = None
    print(f"DIPPER模型加载失败: {e}")
    try:
        model_name = "tuner007/pegasus_paraphrase"
        pegasus_model = pipeline(
            "text2text-generation",
            model=model_name,
            tokenizer=model_name,
            device=device,
            use_fast=True
        )
        print("Pegasus模型加载成功！")
    except Exception as e2:
        pegasus_model = None
        print(f"Pegasus模型也加载失败: {e2}")

def paraphrase_model_attack(text: str) -> str:
    """使用 DIPPER 模型生成高质量释义"""
    if not dipper_model and not pegasus_model:
        return paraphrase_attack(text)
        
    if dipper_model is not None:
        paraphrase = dipper_model(
            text, 
            max_length=512,
            do_sample=True,
            top_p=0.75,
            top_k=None,
            temperature=1.0,
            num_return_sequences=1,
            num_beams=1,  # DIPPER 用采样
        )
        return paraphrase[0]['generated_text'].strip()
    else:
        result = pegasus_model(
            f"paraphrase: {text}",  # 需要 "paraphrase:" 前缀
            max_length=60, 
            truncation=True,
            do_sample=True,  # 使用采样更快，而非beam search
            length_penalty=None,  # 显式设置为None
            num_return_sequences=1,
            num_beams=1,
            top_k=30,  # 配合采样使用
            top_p=0.9,
            temperature=0.8
        )
        return result[0]['generated_text'].strip()

# 攻击函数列表和对应的比例
attack_functions = [
    (alternative_spelling, 0.2),    
    (article_deletion, 0.05), 
    (insert_paragraphs, 0.0),         # 插入换行符攻击
    (upper_lower_swap, 0.0),          
    (zero_width_space_insertion, 0.0), # 零宽空格攻击
    (whitespace_insertion, 0.1),
    (homoglyph_substitution, 0.05),     # 同形异义攻击
    (number_swap, 0.1),              
    (misspelling_insertion, 0.2),   
    (paraphrase_attack, 0.0),      
    (paraphrase_model_attack, 0.2),   # 增强版释义攻击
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
    # 随机选择要攻击的数据样本，保持攻击率不低于0.5
    attack_indices = random.sample(range(len(augmented_data)), int(len(augmented_data) * attack_rate))
    # 应用攻击
    for idx in attack_indices:
        augmented_data.at[idx, 'text'] = apply_adversarial_attacks(augmented_data.at[idx, 'text'])
    return augmented_data

# 统计特征名称
extra_feature_names = [
    'avg_word_length',  # 'text_length', 'word_count', 
    'upper_ratio', 'digit_ratio', 'punctuation_count',
    'special_char_ratio', 'sentence_count', 'lexical_diversity',
    'exclamation_count', 'dash_count', 'colon_count', 'question_count'
]
# 提取统计特征函数
def extract_statistical_features(df):
    # # 文本总字符数
    # df['text_length'] = df['text'].apply(len)
    # # 单词数量特征
    # df['word_count'] = df['text'].apply(lambda x: len(x.split()) if x else 0)
    # 平均单词长度特征
    df['avg_word_length'] = df['text'].apply(
        lambda x: np.mean([len(word) for word in x.split()]) if x and x.split() else 0
    )
    # 数字比例特征
    df['digit_ratio'] = df['text'].apply(
        lambda x: sum(1 for c in x if c.isdigit()) / len(x) if x and len(x) > 0 else 0
    )
    # 大写字母比例特征
    df['upper_ratio'] = df['text'].apply(
        lambda x: sum(1 for c in x if c.isupper()) / len(x) if x and len(x) > 0 else 0
    )
    # 标点符号数量特征
    import string
    df['punctuation_count'] = df['text'].apply(
        lambda x: sum(1 for c in x if c in string.punctuation) if x else 0
    )
    # 特殊字符比例特征
    df['special_char_ratio'] = df['text'].apply(
        lambda x: sum(1 for c in x if not c.isalnum() and c != ' ') / len(x) 
        if x and len(x) > 0 else 0
    )
    # 句子数量特征（按句号、感叹号、问号分割）
    df['sentence_count'] = df['text'].apply(
        lambda x: len(re.findall(r'[^.!?]+[.!?]', x)) if x else 0
    )
    # 词汇丰富度特征（unique words比例）
    df['lexical_diversity'] = df['text'].apply(
        lambda x: len(set(x.lower().split())) / len(x.split()) 
        if x and len(x.split()) > 0 else 0
    )
    # 感叹号数量特征
    df['exclamation_count'] = df['text'].apply(
        lambda x: x.count('!') if x else 0
    )
    # 破折号数量特征
    df['dash_count'] = df['text'].apply(
        lambda x: x.count('-') if x else 0
    )
    # 问号数量特征
    df['question_count'] = df['text'].apply(
        lambda x: x.count('?') if x else 0
    )
    # 冒号数量特征
    df['colon_count'] = df['text'].apply(
        lambda x: x.count(':') if x else 0
    )
    # 统计特征标准化
    df[extra_feature_names] = StandardScaler().fit_transform(df[extra_feature_names].values)
    return df

# 提取BERT最后一层的[CLS]向量（768维）
def extract_bert_features(texts, model_name="distilbert-base-uncased", max_length=512):
    # 加载BERT模型（不包含分类头）
    model = AutoModel.from_pretrained(model_name)
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()
    bert_features = []
    
    with torch.no_grad():
        for text in texts:
            inputs = tokenizer(
                text, 
                max_length=max_length, 
                padding="max_length", 
                truncation=True, 
                return_tensors="pt"  # 返回PyTorch张量
            )
            inputs = {k: v.to(device) for k, v in inputs.items()}
            # 前向传播获取最后一层隐藏状态
            outputs = model(**inputs)
            last_hidden_state = outputs.last_hidden_state
            # 提取[CLS] token的特征（第一个token）
            cls_embedding = last_hidden_state[:, 0, :].cpu().numpy()
            bert_features.append(cls_embedding[0])
    del model
    torch.cuda.empty_cache()
    
    return np.array(bert_features)

# TF-IDF特征提取函数
def extract_tfidf_features(texts, max_features=768):
    vectorizer = TfidfVectorizer(
        max_features=max_features,
        ngram_range=(1, 1),
        min_df=2,
        max_df=0.9,
        sublinear_tf=True,
        use_idf=True,
        analyzer='word',
        norm='l2'
    )
    X_tfidf = vectorizer.fit_transform(texts)
    return X_tfidf, vectorizer

# 融合BERT特征、统计特征和TF-IDF特征
def fuse_features(bert_features, statistical_features, tfidf_features=None, method="concat"):
    if method == "concat":
        # 直接拼接所有特征
        if tfidf_features is not None:
            # 将稀疏矩阵转换为稠密矩阵
            tfidf_dense = tfidf_features.toarray()
            fused_features = np.concatenate([bert_features, tfidf_dense, statistical_features], axis=1)
        else:
            fused_features = np.concatenate([bert_features, statistical_features], axis=1)
    elif method == "weighted":
        # BERT特征与TF-IDF特征加权融合，与统计特征拼接
        bert_weight = 0.8
        tfidf_weight = 0.2
        if tfidf_features is not None:
            tfidf_dense = tfidf_features.toarray()
            # 归一化特征
            bert_features_norm = StandardScaler().fit_transform(bert_features)
            tfidf_dense_norm = StandardScaler().fit_transform(tfidf_dense)
            statistical_features_norm = StandardScaler().fit_transform(statistical_features)
            bert_tfidf_weighted = (bert_weight * bert_features_norm + 
                                 tfidf_weight * tfidf_dense_norm)
            fused_features = np.concatenate([bert_tfidf_weighted, statistical_features_norm], axis=1)
        else:
            bert_features_norm = StandardScaler().fit_transform(bert_features)
            statistical_features_norm = StandardScaler().fit_transform(statistical_features)
            fused_features = np.concatenate([bert_features_norm, statistical_features_norm], axis=1)
    
    return fused_features

def preprocess_text(text, max_words=512, keep_head=256, keep_tail=256):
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
    for char, replaced in homoglyph_map.items():
        text = text.replace(char, replaced)
    # 保留字母、数字和基本标点符号
    text = re.sub(r'[^a-zA-Z0-9\s.,!?;:\-()]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    text = re.sub(r'\n{2,}', '', text)
    # 转换为小写
    text = text.lower()    
    # 长文本截断处理：优先保留头部和尾部信息
    words = text.split()
    if len(words) > max_words:
        truncated_words = words[:keep_head] + words[-keep_tail:]
        # 如果总长度超过max_words，进一步截断
        if len(truncated_words) > max_words:
            truncated_words = truncated_words[:max_words]
        text = ' '.join(truncated_words)
    
    return text

def load_data(sample_fraction=1.0, augment=False):
    # test_data = pd.read_csv("/kaggle/input/sufe-nlp-25-project-1/test_dataset.csv")
    # train_data = pd.read_csv("/kaggle/input/sufe-nlp-25-project-1/train_dataset.csv")
    # train_attack_data = pd.read_csv("/kaggle/input/sufe-nlp-25-project-1/train_attack_data.csv")
    train_data = pd.read_csv("train_dataset.csv")
    train_attack_data = pd.read_csv("train_attack_data.csv")
    test_data = pd.read_csv("test_dataset.csv")
    train_data['text'] = train_data['text'].fillna('').astype(str)
    train_attack_data['text'] = train_attack_data['text'].fillna('').astype(str)
    # 数据采样（对合并后的训练数据采样）
    if sample_fraction < 1.0:
        train_data = train_data.sample(frac=sample_fraction, random_state=42)
    if augment:
        print('正在进行文本攻击')
        start = time.time()
        train_data = adversarial_attack_augment(train_data, attack_rate=0.5)
        time_use = time.time() - start
        print(f"文本攻击用时：{time_use:.2f}秒")
    # 数据处理
    train_data["text"] = train_data["text"].apply(preprocess_text)
    train_attack_data["text"] = train_attack_data["text"].apply(preprocess_text)
    test_data["text"] = test_data["text"].apply(preprocess_text)
    # 去缺失值
    train_data = train_data[train_data["text"] != ""].reset_index(drop=True)
    train_attack_data = train_attack_data[train_attack_data["text"] != ""].reset_index(drop=True)
    # 实现3折的数据划分策略
    attack_label_0 = train_attack_data[train_attack_data["label"] == 0]
    attack_label_1 = train_attack_data[train_attack_data["label"] == 1]
    attack_label_2 = train_attack_data[train_attack_data["label"] == 2]
    attack_label_3 = train_attack_data[train_attack_data["label"] == 3]
    # 将每个非标签0的组划分为3份
    def split_into_folds(df, n_splits=3, random_state=42):
        # 将数据打乱
        df_shuffled = df.sample(frac=1, random_state=random_state).reset_index(drop=True)
        # 计算每份的大小
        fold_size = len(df_shuffled) // n_splits
        # 划分数据
        folds = []
        for i in range(n_splits):
            start = i * fold_size
            if i == n_splits - 1:
                # 最后一份包含剩余所有数据
                folds.append(df_shuffled.iloc[start:].reset_index(drop=True))
            else:
                folds.append(df_shuffled.iloc[start:start+fold_size].reset_index(drop=True))
        return folds
    # 划分每个标签组为3份
    folds_label_1 = split_into_folds(attack_label_1)
    folds_label_2 = split_into_folds(attack_label_2)
    folds_label_3 = split_into_folds(attack_label_3)
    # 创建3个验证集
    val_folds = []
    for i in range(3):
        # 每个验证集包含所有标签0的数据和1/3的其他标签数据
        val_fold = pd.concat([
            attack_label_0,
            folds_label_1[i],
            folds_label_2[i],
            folds_label_3[i]
        ]).reset_index(drop=True)
        val_fold = val_fold.sample(frac=1, random_state=42).reset_index(drop=True)
        val_folds.append(val_fold)

    return train_data, val_folds, test_data

model_name = "microsoft/deberta-v3-base" # "distilbert-base-uncased"  # "roberta-base" distilroberta-base文本分类任务性能更好 # "distilbert-base-uncased"比"bert-base-uncased"更小更快
class TextClassificationDataset(Dataset):
    """文本分类数据集"""
    def __init__(self, texts, labels=None, tokenizer_name=model_name, max_length=256):
        self.texts = texts
        self.labels = labels
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
        self.max_length = max_length
    
    def __len__(self):
        return len(self.texts)
    
    def __getitem__(self, idx):        
        # 编码文本
        encoding = self.tokenizer(
            self.texts[idx],
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt"
        )
        # 移除batch维度
        encoding = {key: val.squeeze(0) for key, val in encoding.items()}
        # 添加标签（训练集）
        if self.labels is not None:
            encoding["labels"] = torch.tensor(self.labels[idx], dtype=torch.long)
        return encoding

# 统计+语义混合模型配置
HYBRID_MODEL = True  # 启用混合模型
FEATURE_FUSION_METHOD = "concat"  # 特征融合方法: concat, weighted
CLASSIFIER_TYPE = "mlp"  # 分类器类型: svm, mlp

sample_fraction = 1
train_data, val_folds, test_data = load_data(sample_fraction, False)
print(f"训练集大小: {len(train_data)}")
# print(f"训练集标签分布: {train_data['label'].value_counts()}")
for i in range(3):
    print(f"===== 第 {i+1} 折 =====")
    print(f"验证集大小: {len(val_folds[i])}")
    # print(f"验证集标签分布: {val_folds[i]['label'].value_counts()}")

num_labels = len(train_data['label'].unique())
all_test_preds = np.zeros((len(test_data), num_labels))
cv_scores = []
start = time.time()
train_data = extract_statistical_features(train_data)
train_bert_features = extract_bert_features(train_data['text'].tolist(), model_name)
train_tfidf, vectorizer = extract_tfidf_features(train_data['text'].tolist())
X_train_fused = fuse_features(train_bert_features, 
            train_data[extra_feature_names].values,
            train_tfidf, FEATURE_FUSION_METHOD)
test_data = extract_statistical_features(test_data)
test_bert_features = extract_bert_features(test_data['text'].tolist(), model_name)
test_tfidf = vectorizer.transform(test_data['text'].tolist())
X_test_fused = fuse_features(test_bert_features,
            test_data[extra_feature_names].values,
            test_tfidf, FEATURE_FUSION_METHOD)
time_used = time.time() - start
print(f"融合特征维度: {X_train_fused.shape}")
print(f"特征提取+融合时间: {time_used:.2f}秒")   

# 混合模型训练函数
def train_hybrid_model():
    """训练统计+语义混合模型"""    
    cv_scores = []
    all_test_preds = np.zeros((len(test_data), num_labels))
    
    for fold in range(3):
        print(f"===== 开始训练第 {fold+1} 折 =====")
        current_val_data = val_folds[fold]
        print("提取统计特征...")
        current_val_data = extract_statistical_features(current_val_data.copy())
        print("提取BERT特征...")
        val_bert_features = extract_bert_features(current_val_data['text'].tolist(), model_name)
        print("提取TF-IDF特征...")
        X_val_tfidf = vectorizer.transform(current_val_data['text'].tolist())
        # 特征融合
        X_val_fused = fuse_features(
            val_bert_features,
            current_val_data[extra_feature_names].values,
            X_val_tfidf,
            FEATURE_FUSION_METHOD
        )
        # 获取标签
        y_train = train_data['label'].values
        y_val = current_val_data['label'].values
        print(f"验证集大小: {len(y_val)}")
        
        # 训练分类器
        print("训练分类器...")
        if CLASSIFIER_TYPE == "svm":
            # SVM分类器
            classifier = SVC(
                C=1.0,        # L2正则化参数
                kernel='rbf',  # 径向基函数核
                gamma='scale',  # 自动选择gamma
                probability=True,
                random_state=42
            )
        else:
            # MLP分类器
            classifier = MLPClassifier(
                validation_fraction=0.20,
                hidden_layer_sizes=(512, 256, 128, 64),
                activation='relu',
                solver='adam',
                alpha=0.001,
                learning_rate='adaptive',
                max_iter=1500,
                early_stopping=True,
                n_iter_no_change=50,
                random_state=42
            )
        
        # 训练模型
        start = time.time()
        classifier.fit(X_train_fused, y_train)
        time_use = time.time() - start
        print(f"第 {fold+1} 折训练用时: {time_use:.2f}s")
        
        # 评估训练集
        train_preds = classifier.predict(X_train_fused)
        train_accuracy = accuracy_score(y_train, train_preds)
        train_f1 = f1_score(y_train, train_preds, average='weighted')
        print(f"第 {fold+1} 折训练集准确率: {train_accuracy:.4f}, 加权F1: {train_f1:.4f}")
        
        # 评估验证集
        val_preds = classifier.predict(X_val_fused)
        val_accuracy = accuracy_score(y_val, val_preds)
        val_f1 = f1_score(y_val, val_preds, average='weighted')
        print(f"第 {fold+1} 折验证集准确率: {val_accuracy:.4f}, 加权F1: {val_f1:.4f}")
        cv_scores.append(val_f1)
        
        # 预测测试集
        test_preds = classifier.predict_proba(X_test_fused)
        all_test_preds += test_preds
    
    print(f"所有验证集加权F1: {np.mean(cv_scores):.4f} ± {np.std(cv_scores):.4f}")
    
    # 生成最终测试集预测结果
    test_predictions = np.argmax(all_test_preds, axis=1)
    submission = pd.DataFrame({
        "ID": test_data["ID"],
        "pred_label": test_predictions
    })
    
    mean_pred = np.mean(test_predictions)
    filename = f"submission_deberta&{CLASSIFIER_TYPE}-{mean_pred:.3f}.csv"
    submission.to_csv(filename, index=False)
    print(f"提交文件已生成: {filename}")
    return mean_pred

# 传统BERT模型训练函数
def train_bert_model():
    """训练传统BERT模型"""
    print("===== 开始训练传统BERT模型 =====")
    
    # 定义训练参数
    training_args = TrainingArguments(
        output_dir="./results",
        logging_dir="./logs",
        per_device_train_batch_size=32,  
        per_device_eval_batch_size=64,   
        gradient_accumulation_steps=2,
        warmup_ratio=0.1,
        weight_decay=0.1,
        learning_rate=1e-5,
        max_grad_norm=1,
        label_smoothing_factor=0.1,
        lr_scheduler_type="cosine",
        num_train_epochs=5,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        logging_steps=50,
        eval_steps=50,
        eval_strategy="steps",
        save_strategy="steps",
        save_total_limit=1,
        report_to='tensorboard',
        fp16=True,
        dataloader_num_workers=4,
        dataloader_pin_memory=True,
        prediction_loss_only=False
    )
    
    # 定义评估函数
    def compute_metrics(pred):
        labels = pred.label_ids
        preds = pred.predictions.argmax(-1)
        accuracy = accuracy_score(labels, preds)
        f1_weighted = f1_score(labels, preds, average='weighted')
        return {
            "accuracy": accuracy,
            "f1_weighted": f1_weighted
        }
    
    cv_scores = []
    all_test_preds = np.zeros((len(test_data), num_labels))
    
    # 3折
    for fold in range(3):
        print(f"\n===== 开始训练第 {fold+1} 折 =====")
        
        # 获取当前折的训练集和验证集
        train_data = train_data
        current_val_data = val_folds[fold]
        
        # 创建数据集
        train_dataset = TextClassificationDataset(
            train_data['text'].tolist(),
            train_data['label'].tolist(),
            tokenizer_name=model_name
        )
        
        val_dataset = TextClassificationDataset(
            current_val_data['text'].tolist(),
            current_val_data['label'].tolist(),
            tokenizer_name=model_name
        )
        
        config = AutoConfig.from_pretrained(
            model_name,
            num_labels=num_labels,
            cache_dir="./models",
            hidden_dropout_prob=0.1,
            attention_probs_dropout=0.1,
            classifier_dropout=0.2
        )
        
        model = AutoModelForSequenceClassification.from_pretrained(
            model_name,
            config=config
        )
        
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model.to(device)
        
        trainer = Trainer(
            model=model,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=val_dataset,
            compute_metrics=compute_metrics,
            callbacks=[EarlyStoppingCallback(early_stopping_patience=2)]
        )
        
        start = time.time()
        trainer.train()
        time_use = time.time() - start
        print(f"第 {fold+1} 折训练用时: {time_use:.2f}s")
        
        # 评估训练集
        train_result = trainer.evaluate(eval_dataset=train_dataset, metric_key_prefix="train")
        print(f"第 {fold+1} 折训练集准确率: {train_result['train_accuracy']:.4f}, 加权F1: {train_result['train_f1_weighted']:.4f}")
        
        # 评估验证集
        val_result = trainer.evaluate(eval_dataset=val_dataset)
        print(f"第 {fold+1} 折验证集准确率: {val_result['eval_accuracy']:.4f}, 加权F1: {val_result['eval_f1_weighted']:.4f}")
        cv_scores.append(val_result['eval_f1_weighted'])
        
        # 预测测试集
        test_dataset = TextClassificationDataset(test_data['text'].tolist())
        test_preds = trainer.predict(test_dataset).predictions
        all_test_preds += test_preds
        
        del model, trainer
        torch.cuda.empty_cache()
    
    print(f"验证集加权F1均值: {np.mean(cv_scores):.4f} ± {np.std(cv_scores):.4f}")
    
    # 生成最终测试集预测结果
    test_predictions = np.argmax(all_test_preds, axis=1)
    
    # 保存预测结果
    if np.mean(cv_scores) >= 0.70 and np.mean(cv_scores) <= 0.80:
        submission = pd.DataFrame({
            "ID": test_data["ID"],
            "pred_label": test_predictions
        })
        submission.to_csv(f"submission_{model_name}.csv", index=False)
        print(f"提交文件已生成: submission_{model_name}.csv")
    
    import shutil
    if os.path.exists("./results"):
        shutil.rmtree("./results")
    if os.path.exists("./logs"):
        shutil.rmtree("./logs")
    if os.path.exists("./models"):
        shutil.rmtree("./models")
    if os.path.exists("./cache"):
        shutil.rmtree("./cache")
    print("临时文件已清理")
    
    return np.mean(cv_scores)

# 主函数
def main():
    """主函数 - 选择训练模式"""
    print("===== 文本分类模型训练 =====")
    print(f"当前配置: HYBRID_MODEL={HYBRID_MODEL}, CLASSIFIER_TYPE={CLASSIFIER_TYPE}")
    
    if HYBRID_MODEL:
        # 训练混合模型
        hybrid_score = train_hybrid_model()
        
        # 可选：与传统BERT模型对比
        compare_models = False
        if compare_models:
            print("\n===== 与传统BERT模型对比 =====")
            bert_score = train_bert_model()
            print(f"混合模型F1: {hybrid_score:.4f}, BERT模型F1: {bert_score:.4f}")
            if hybrid_score > bert_score:
                print("混合模型性能优于传统BERT模型")
            else:
                print("传统BERT模型性能更好")
    else:
        # 训练传统BERT模型
        train_bert_model()

# 执行主函数
if __name__ == "__main__":
    main()

# try:
#     from raid import run_detection, run_evaluation
#     from raid.utils import load_data
#     RAID_AVAILABLE = True
# except ImportError:
#     print("RAID 库未安装，将跳过 RAID 基准测试")
#     RAID_AVAILABLE = False
# # 集成 RAID 数据集作为攻击语料库 - 已停用
# def load_raid_attack_corpus():
#     """加载 RAID 数据集作为攻击语料库"""
#     if not RAID_AVAILABLE:
#         return None
#     try:
#         # 加载 RAID 数据集
#         raid_df = load_data(split="train")
#         print(f"RAID 数据集加载成功，包含 {len(raid_df)} 个样本")
#         # 提取文本数据作为攻击语料库
#         raid_corpus = raid_df['text'].tolist()
#         return raid_corpus
#     except Exception as e:
#         print(f"RAID 数据集加载失败: {e}")
#         return None
# # 初始化 RAID 攻击语料库 - 已停用
# raid_attack_corpus = load_raid_attack_corpus()
# raid_attack_corpus = None
# # 扩展现有攻击方法，使用 RAID 语料库进行增强
# def enhanced_paraphrase_attack(text: str) -> str:
#     """结合本地规则和 RAID 语料库的增强释义攻击"""
#     # 首先尝试使用 DIPPER 模型生成释义
#     paraphrased_text = paraphrase_model_attack(text)
#     # 如果有 RAID 语料库且需要进一步增强
#     if raid_attack_corpus and random.random() < 0.3:  # 30% 概率使用 RAID 语料库增强
#         # 随机选择 RAID 语料库中的文本片段进行混合
#         raid_text = random.choice(raid_attack_corpus)
        
#         # 提取关键词
#         from sklearn.feature_extraction.text import CountVectorizer
#         import nltk
#         from nltk.corpus import stopwords
        
#         try:
#             nltk.data.find('corpora/stopwords')
#         except LookupError:
#             nltk.download('stopwords')
            
#         stop_words = set(stopwords.words('english'))
        
#         # 提取原文本的关键词
#         vectorizer = CountVectorizer(stop_words=stop_words, max_features=5)
#         vectorizer.fit([text])
#         keywords = list(vectorizer.vocabulary_.keys())
        
#         if keywords:
#             # 如果找到关键词，尝试将 RAID 文本中的相关内容与原文本结合
#             # 这里使用简单的方法，实际应用中可以使用更复杂的文本融合技术
#             pass
    
#     return paraphrased_text
# # 使用 RAID 基准测试评估模型
# def evaluate_on_raid(model):
#     """使用 RAID 基准测试评估模型性能"""
#     if not RAID_AVAILABLE:
#         print("RAID 库不可用，跳过 RAID 评估")
#         return None
#     try:
#         # 定义检测器函数
#         def raid_detector(texts: list[str]) -> list[float]:
#             # 创建临时数据集
#             temp_dataset = TextClassificationDataset(texts, labels=None, tokenizer_name=model_name)
#             # 进行预测
#             trainer = Trainer(model=model, args=TrainingArguments(output_dir="./temp"))
#             predictions = trainer.predict(temp_dataset)
#             # 获取置信度分数（取最大概率）
#             scores = np.max(torch.softmax(torch.tensor(predictions.predictions), dim=1).numpy(), axis=1)
#             return scores.tolist()
        
#         # 加载 RAID 数据集
#         raid_df = load_data(split="train")
#         # 运行检测
#         predictions = run_detection(raid_detector, raid_df)
#         # 运行评估
#         evaluation_result = run_evaluation(predictions, raid_df)
#         print("RAID 基准测试结果:")
#         print(evaluation_result)
#         return evaluation_result
#     except Exception as e:
#         print(f"RAID 评估失败: {e}")
#         return None
