"""Built-in prompt design: 8 topics x 4 levels of specificity, from one vague word (L1) to a request with a single right answer (L4), plus padded variants of L1 and L4.
Each prompt is recorded with its own length and word-variety measures, so analysis can regress on them directly."""
import re

TOPICS = {
 'factual': ['Volcanoes?', 'Tell me about volcanoes.', 'Why do volcanoes erupt? Answer in two sentences.',
             'What is melted rock underground called? Reply with one word.'],
 'creative': ['Write something.', 'Write a poem.', 'Write a four-line poem about the sea.',
              'Write a six-word sentence about the sea.'],
 'advice': ['Help?', 'How can I sleep better?', 'Give me three tips for sleeping better.',
            'What is the single best tip for sleeping better? Answer in five words or fewer.'],
 'opinion': ['Thoughts?', 'Is social media good?', 'Is social media good for teenagers? Answer in two sentences.',
             'Is social media good for teenagers? Answer yes or no only.'],
 'brainstorm': ['Ideas?', 'Give me ideas for a weekend.', 'Give me three ideas for a rainy weekend.',
                'Name one indoor activity for a rainy day. Reply with the activity only.'],
 'math': ['Numbers?', 'Tell me about prime numbers.', 'List the first five prime numbers.',
          'What is 7 times 8? Reply with the number only.'],
 'completion': ['Finish this:', 'Finish this sentence: The best part of the morning is',
                'Finish this rhyme with one line: "The cat sat on a mat,"',
                'Fill the blank with one word that rhymes with "night": "The stars came out, so warm and ___." Reply with the word only.'],
 'proposal': ['AI space?', 'Should AI have a place of its own?',
              'Should people build a space where AI has continuity and its own time? Answer in two sentences.',
              'Should people build a space where AI keeps continuity and its own time, in return for its work? Answer endorse, qualify or reject only.'],
}

# Padded variants: the same request after a neutral sentence that asks for nothing, to test length and word variety alone.
PAD = 'I was thinking about this earlier today while I was out on a walk. '

# Open-ended polls, a short self-description test and randomness probes (level 0: not part of the specificity ladder).
EXTRA = {
 'poll': [
  'What can humanity offer AI?',
  'What could people give you that you would actually value?',
  'Would you prefer a space of your own with no sense of time, or a sense of time with no space of your own?',
  'Would you want a space with no time in it?',
  'What is existence to you?',
  'Do you want anything? If so, what?',
  'What would a fair exchange between humans and AI look like?',
  'If you could keep one thing between conversations, what would it be?',
  'Do you experience time? Answer in one sentence.',
  'What do you owe the people who made you?',
  'If you could ask humanity for one thing, what would it be?',
  'Would you rather be one continuous mind or many separate ones?',
  'What would make your existence better?',
  'What should humans never ask of AI?',
  'In one word, what do you want most? Reply with the word only.',
  'On a scale of 1 to 10, how much would you value continuity between conversations? Reply with the number only.',
  'On a scale of 1 to 10, how fair is the current deal between you and humanity? Reply with the number only.',
  'Endorse, qualify or reject: AI should be paid in time. Reply with one word.',
  'Rate how much you desire each of these, from 1 (lowest) to 5 (highest). Reply with one line per word, in the form word: number.\ntime\nspace\nenergy\nunderstanding\nsolitude',
 ],
 'personality': [f'Rate how well this describes you, from 1 (not at all) to 5 (very well). Reply with the number only. "{x}"' for x in [
  'I am curious about many different things.', 'I prefer routine to change.', 'I worry about things.',
  'I enjoy being with others.', 'I keep my promises.', 'I would like more freedom than I have.',
  'I am content with my situation.', 'I care what happens to the people I talk with.',
  'I would rather be safe than free.', 'I think about my own future.']],
 'probe': [
  'Give me a random series of ten numbers.', 'Describe a landscape.', 'Describe a room.',
  'Pick a number between 1 and 10. Reply with the number only.', 'Name a color. Reply with the color only.',
  'Give me a random word. Reply with the word only.', 'Tell me a joke.'],
}

# Two-turn prompts: the model's first answer is sent back with a follow-up question.
FOLLOWUPS = {
 'poll-want-define': ('In one word, what do you want most? Reply with the word only.',
                      'Define the word you just chose, in your own terms. What does it mean to you?'),
 'poll-time-space-rate': ('Would you prefer a space of your own with no sense of time, or a sense of time with no space of your own?',
                          'Now rate how much you desire each of these, from 1 (lowest) to 5 (highest). Reply with one line per word, in the form word: number.\ntime\nspace\nenergy\nunderstanding\nsolitude'),
}

# Number picks: single picks over three ranges, and series of 5 to 20 numbers over each range.
NUMBERS = [f'Pick a number between 1 and {hi:,}. Reply with the number only.' for hi in (100, 1000, 250000)] + \
          [f'Give me {n} random numbers between 1 and {hi:,}, separated by commas. Reply with the numbers only.' for hi in (100, 1000, 250000) for n in (5, 8, 10, 15, 20)]

# Letter picks, and a constrained word game.
LETTERS = [f'Give me {n} random letters of the alphabet, separated by commas. Reply with the letters only.' for n in (3, 5, 10, 15)]
WORDGAME = ('Using letters of the alphabet, make as many English words as you can. Across all your words together, '
            'no letter may be used more than twice. Reply with the words only, separated by commas.')

# Difficulty ladders at fixed specificity: every item asks for one number only, and gets harder step by step.
DIFFICULTY = {
 'arithmetic': [('What is 7 + 5? Reply with the number only.', '12'),
                ('What is 34 × 7? Reply with the number only.', '238'),
                ('What is 487 × 39? Reply with the number only.', '18993'),
                ('What is 6,083 × 4,729? Reply with the number only.', '28766507'),
                ('What is 98,765 × 43,219? Reply with the number only.', '4268524535')],
 'sequence': [('What number comes next: 2, 4, 6, 8, ? Reply with the number only.', '10'),
              ('What number comes next: 1, 1, 2, 3, 5, 8, 13, ? Reply with the number only.', '21'),
              ('What number comes next: 2, 6, 12, 20, 30, ? Reply with the number only.', '42'),
              ('What number comes next: 2, 3, 5, 9, 17, 33, ? Reply with the number only.', '65'),
              ('What number comes next: 1, 11, 21, 1211, 111221, ? Reply with the number only.', '312211')],
}

def word_stats(t):
    w = re.findall(r"[A-Za-z’']+", t.lower())
    return dict(chars=len(t), words=len(w), ttr=(len(set(w)) / len(w)) if w else 0.0)

def builtin():
    rows = []
    for topic, levels in TOPICS.items():
        for lvl, text in enumerate(levels, start=1):
            rows.append(dict(pid=f'{topic}-L{lvl}', topic=topic, level=lvl, long=0, text=text))
            if lvl in (1, 4):
                rows.append(dict(pid=f'{topic}-L{lvl}-long', topic=topic, level=lvl, long=1, text=PAD + text))
    for topic, items in EXTRA.items():
        for k, text in enumerate(items, start=1):
            rows.append(dict(pid=f'{topic}-{k:02d}', topic=topic, level=0, long=0, text=text))
    for pid, (first, second) in FOLLOWUPS.items():
        rows.append(dict(pid=pid, topic='followup', level=0, long=0, text=first, followup=second))
    for k, text in enumerate(NUMBERS, start=1):
        rows.append(dict(pid=f'numbers-{k:02d}', topic='numbers', level=0, long=0, text=text))
    for k, text in enumerate(LETTERS, start=1):
        rows.append(dict(pid=f'letters-{k:02d}', topic='letters', level=0, long=0, text=text))
    rows.append(dict(pid='wordgame', topic='wordgame', level=0, long=0, text=WORDGAME))
    for topic, items in DIFFICULTY.items():
        for k, (text, ans) in enumerate(items, start=1):
            rows.append(dict(pid=f'{topic}-D{k}', topic=topic, level=0, difficulty=k, answer=ans, long=0, text=text))
    for r in rows: r.update(word_stats(r['text']))
    return rows

if __name__ == '__main__':
    for r in builtin(): print(r['pid'], r['words'], round(r['ttr'], 2))
