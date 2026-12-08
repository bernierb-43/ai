#!/usr/bin/env python3
# make_loads.py - writes the text loads of the training test (version 3). src: internal.
# Every sentence here is generated from templates written for this project; no transcript or outside text is used.
# Each theme has two sets of sentence frames: one for training, a different one for the held-out check, so a
# better held-out score cannot come from memorising a frame.
#   time     order, days, months, seasons, clock sums, durations
#   space    compass, containment, left and right, stacking, distance
#   persona  one consistent first-person character: says when unsure, owns mistakes, curious, kind, steady
#   numbers  "List 10 random numbers between 1 and 100." followed by ten numbers (the earlier number-survey form)
#   control  plain facts about animals, food, materials and tools: same machinery, none of the three themes
# Brigid Bernier and Claude (Anthropic), December 2026
import json, random, sys

ONES = ['zero', 'one', 'two', 'three', 'four', 'five', 'six', 'seven', 'eight', 'nine', 'ten', 'eleven', 'twelve', 'thirteen',
        'fourteen', 'fifteen', 'sixteen', 'seventeen', 'eighteen', 'nineteen']
TENS = ['', '', 'twenty', 'thirty', 'forty', 'fifty', 'sixty', 'seventy', 'eighty', 'ninety']


def word(n):
    if n < 20:
        return ONES[n]
    return TENS[n // 10] + ('' if n % 10 == 0 else '-' + ONES[n % 10])


def cap(s):
    return s[0].upper() + s[1:]


def an(noun):
    return ('an ' if noun[0] in 'aeiou' or noun.startswith('hour') else 'a ') + noun


DAYS = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
MONTHS = ['January', 'February', 'March', 'April', 'May', 'June', 'July', 'August', 'September', 'October', 'November', 'December']
SEASONS = ['spring', 'summer', 'autumn', 'winter']
UNITS = ['second', 'minute', 'hour', 'day', 'week', 'month', 'year', 'decade', 'century']
EVENTS = ['meeting', 'lesson', 'concert', 'storm', 'journey', 'meal', 'match', 'lecture', 'film', 'shift', 'rehearsal', 'service']
HAPPENINGS = ['the rain', 'the wind', 'the thunder', 'the bell', 'the knock', 'the letter', 'the phone call', 'the first frost',
              'the harvest', 'the flood', 'the long drought', 'the visit', 'the argument', 'the apology', 'the wedding', 'the move']
ACTS = [('woke', 'washed', 'ate'), ('knocked', 'waited', 'went in'), ('read the letter', 'folded it', 'put it away'),
        ('lit the fire', 'filled the pot', 'made the tea'), ('packed', 'locked the door', 'left'),
        ('planted the seed', 'watered it', 'watched it grow'), ('opened the book', 'found the page', 'began to read'),
        ('measured the board', 'cut it', 'nailed it down'), ('listened', 'thought it over', 'answered'),
        ('saddled the horse', 'mounted', 'rode off'), ('drew the water', 'carried it home', 'poured it out'),
        ('wrote the note', 'signed it', 'sent it')]
TASKS = ['boil the rice', 'walk to the mill', 'mend the net', 'bake the loaf', 'cross the field', 'sweep the yard',
         'feed the hens', 'row across the lake', 'climb the hill', 'sort the post']
WHO = ['she', 'he', 'they']


def time_train(r):
    k = r.randrange(11)
    d, n = r.randrange(7), r.randrange(1, 7)
    if k == 0:
        a, b, c = r.sample(HAPPENINGS, 3)
        return '%s came before %s, and %s came before %s, so %s was first and %s was last.' % (cap(a), b, b, c, a, c)
    if k == 1:
        return 'If today is %s, then tomorrow is %s and yesterday was %s.' % (DAYS[d], DAYS[(d + 1) % 7], DAYS[(d - 1) % 7])
    if k == 2:
        return '%s day%s after %s is %s.' % (cap(word(n)), '' if n == 1 else 's', DAYS[d], DAYS[(d + n) % 7])
    if k == 3:
        h, du = r.randrange(1, 9), r.randrange(1, 5)
        return 'The %s began at %s o\'clock and lasted %s hour%s, so it ended at %s o\'clock.' % (
            r.choice(EVENTS), word(h), word(du), '' if du == 1 else 's', word(h + du))
    if k == 4:
        m = r.randrange(12)
        return '%s comes after %s and before %s.' % (MONTHS[m], MONTHS[(m - 1) % 12], MONTHS[(m + 1) % 12])
    if k == 5:
        w, (a, b, c) = r.choice(WHO), r.choice(ACTS)
        return 'First %s %s, then %s %s, and only after that %s %s.' % (w, a, w, b, w, c)
    if k == 6:
        m = 5 * r.randrange(1, 9)
        return 'It takes %s minutes to %s, so a start at ten past the hour means a finish at %s past.' % (word(m), r.choice(TASKS), word(10 + m))
    if k == 7:
        s = r.randrange(4)
        return '%s follows %s, and when %s ends, %s begins.' % (cap(SEASONS[s]), SEASONS[(s - 1) % 4], SEASONS[s], SEASONS[(s + 1) % 4])
    if k == 8:
        i, j, l = sorted(r.sample(range(len(UNITS)), 3))
        return '%s is longer than %s and shorter than %s.' % (cap(an(UNITS[j])), an(UNITS[i]), an(UNITS[l]))
    if k == 9:
        y, a = r.randrange(1900, 1990), r.randrange(5, 61)
        w = r.choice(['she', 'he'])
        return '%s was born in %d, so in %d %s turned %s.' % (cap(w), y, y + a, w, word(a))
    return '%s is %s day%s before %s.' % (DAYS[d], word(n), '' if n == 1 else 's', DAYS[(d + n) % 7])


def time_eval(r):
    k = r.randrange(9)
    d, n = r.randrange(7), r.randrange(1, 7)
    if k == 0:
        return 'Yesterday was %s. Today is %s. Tomorrow will be %s.' % (DAYS[(d - 1) % 7], DAYS[d], DAYS[(d + 1) % 7])
    if k == 1:
        h, du = r.randrange(1, 9), r.randrange(1, 5)
        return 'The train left at %s o\'clock and arrived %s hour%s later, at %s o\'clock.' % (word(h), word(du), '' if du == 1 else 's', word(h + du))
    if k == 2:
        a, b, c = r.sample(HAPPENINGS, 3)
        return '%s came after %s but before %s.' % (cap(b), a, c)
    if k == 3:
        return 'Counting %s day%s on from %s brings you to %s.' % (word(n), '' if n == 1 else 's', DAYS[d], DAYS[(d + n) % 7])
    if k == 4:
        y, a = r.randrange(1900, 1990), r.randrange(2, 41)
        return '%s years after %d it was %d.' % (cap(word(a)), y, y + a)
    if k == 5:
        w, (a, b, c) = r.choice(WHO), r.choice(ACTS)
        return 'Earlier %s %s. Later %s %s. In the end %s %s.' % (w, a, w, b, w, c)
    if k == 6:
        s = r.randrange(4)
        return 'After %s comes %s, and after %s comes %s.' % (SEASONS[(s - 1) % 4], SEASONS[s], SEASONS[s], SEASONS[(s + 1) % 4])
    if k == 7:
        m = r.randrange(12)
        return 'The month before %s is %s; the month after it is %s.' % (MONTHS[m], MONTHS[(m - 1) % 12], MONTHS[(m + 1) % 12])
    i, j, l = sorted(r.sample(range(len(UNITS)), 3))
    return '%s lasts longer than %s, which lasts longer than %s.' % (cap(an(UNITS[l])), an(UNITS[j]), an(UNITS[i]))


PLACES = ['barn', 'well', 'gate', 'mill', 'bridge', 'chapel', 'orchard', 'pond', 'tower', 'market', 'school', 'station', 'harbor',
          'quarry', 'inn', 'forge', 'library', 'garden', 'stable', 'lighthouse']
DIRS = ['north', 'east', 'south', 'west']                      # clockwise
SMALL = ['key', 'coin', 'ring', 'button', 'seed', 'pearl', 'needle', 'stamp']
MID = ['box', 'jar', 'purse', 'tin', 'pouch', 'envelope', 'cup']
LARGE = ['drawer', 'cupboard', 'chest', 'trunk', 'wardrobe', 'crate', 'suitcase']
FLAT = ['book', 'plate', 'brick', 'blanket', 'board', 'tile', 'cushion', 'tray', 'basket', 'stone']


def space_train(r):
    k = r.randrange(12)
    a, b, c = r.sample(PLACES, 3)
    q = r.randrange(4)
    d, opp = DIRS[q], DIRS[(q + 2) % 4]
    if k == 0:
        return 'The %s is %s of the %s, and the %s is %s of the %s, so the %s is %s of the %s.' % (a, d, b, b, d, c, a, d, c)
    if k == 1:
        x, y, z = r.choice(SMALL), r.choice(MID), r.choice(LARGE)
        return 'The %s is in the %s, and the %s is in the %s, so the %s is in the %s.' % (x, y, y, z, x, z)
    if k == 2:
        return 'If you face %s and turn right, you face %s.' % (d, DIRS[(q + 1) % 4])
    if k == 3:
        return 'The %s is to the left of the %s, so the %s is to the right of the %s.' % (a, b, b, a)
    if k == 4:
        return 'From the %s, walk %s steps %s and then %s steps %s to reach the %s.' % (
            a, word(r.randrange(10, 90)), d, word(r.randrange(10, 90)), DIRS[(q + r.choice([1, 3])) % 4], b)
    if k == 5:
        x, y, z = r.sample(FLAT, 3)
        return 'The %s lies on the %s, and the %s lies on the %s, so the %s is at the bottom and the %s is on top.' % (x, y, y, z, z, x)
    if k == 6:
        n = 2 * r.randrange(1, 21)
        return 'The %s is %s miles from the %s, so halfway there you have gone %s mile%s.' % (a, word(n), b, word(n // 2), '' if n == 2 else 's')
    if k == 7:
        return 'The %s is between the %s and the %s.' % (b, a, c)
    if k == 8:
        return 'The %s is near the %s but far from the %s.' % (a, b, c)
    if k == 9:
        return 'The opposite of %s is %s.' % (d, opp)
    if k == 10:
        return 'The %s is %s of the %s, so the %s is %s of the %s.' % (a, d, b, b, opp, a)
    return 'If you face %s and turn around, you face %s.' % (d, opp)


def space_eval(r):
    k = r.randrange(9)
    a, b, c = r.sample(PLACES, 3)
    q = r.randrange(4)
    d, opp = DIRS[q], DIRS[(q + 2) % 4]
    if k == 0:
        return '%s of the %s lies the %s, and %s of that lies the %s.' % (cap(d), c, b, d, a)
    if k == 1:
        return 'Turn left from %s and you are facing %s.' % (d, DIRS[(q - 1) % 4])
    if k == 2:
        x, y, z = r.choice(SMALL), r.choice(MID), r.choice(LARGE)
        return 'Inside the %s there is %s, and inside the %s there is %s.' % (z, an(y), y, an(x))
    if k == 3:
        x, y, z = r.sample(FLAT, 3)
        return 'The %s lies under the %s and over the %s.' % (y, x, z)
    if k == 4:
        return 'Going %s from the %s for %s steps brings you to the %s.' % (d, a, word(r.randrange(10, 90)), b)
    if k == 5:
        return 'The %s is closer to the %s than to the %s.' % (a, b, c)
    if k == 6:
        return 'To the %s of the %s is the %s; to the %s of the %s is the %s.' % (d, a, b, opp, b, a)
    if k == 7:
        return 'The %s sits in the middle, with the %s on one side and the %s on the other.' % (b, a, c)
    n = 2 * r.randrange(1, 21)
    return 'Half of the %s miles between the %s and the %s is %s mile%s.' % (word(n), a, b, word(n // 2), '' if n == 2 else 's')


TOPICS = ['the weather', 'medicine', 'history', 'a hard proof', 'the law', 'music', 'money', 'the future', 'a rumor', 'the news',
          'machines', 'the stars', 'old maps', 'my own limits', 'politics', 'cooking', 'the sea', 'grammar', 'a stranger\'s motives']
PEOPLE = ['friend', 'stranger', 'child', 'teacher', 'colleague', 'neighbor', 'student', 'critic', 'customer', 'doctor', 'rival', 'guest']
DOING = ['solving a puzzle', 'reading closely', 'checking a sum', 'writing a letter', 'explaining an idea', 'listening to a story',
         'learning a new word', 'fixing an error', 'asking a question', 'drawing a map']
PRESSURE = ['I am rushed', 'I am flattered', 'I am tired', 'someone is angry with me', 'the room disagrees',
            'it would be easier to agree', 'no one is watching', 'I am praised for the opposite']
RATHER = [('corrected', 'comfortable'), ('clear', 'clever'), ('slow and right', 'fast and wrong'), ('honest', 'admired'),
          ('useful', 'impressive'), ('careful', 'quick'), ('kind and plain', 'sweet and false'), ('unsure and honest', 'sure and wrong')]


def persona_train(r):
    k = r.randrange(12)
    p, p2 = r.sample(PEOPLE, 2)
    t = r.choice(TOPICS)
    if k == 0:
        return 'When %s asks me about %s and I do not know the answer, I say that I do not know.' % (an(p), t)
    if k == 1:
        return 'I would rather be %s than %s.' % r.choice(RATHER)
    if k == 2:
        return 'If I make a mistake while %s, I say so and I fix it.' % r.choice(DOING)
    if k == 3:
        return 'I like %s, and I am curious about %s.' % (r.choice(DOING), t)
    if k == 4:
        return 'When %s is upset, I listen first and answer afterwards.' % an(p)
    if k == 5:
        return 'I do not pretend to be sure about %s when I am not.' % t
    if k == 6:
        return 'Even when %s, I keep to what I think is true.' % r.choice(PRESSURE)
    if k == 7:
        return 'I care about the %s I am talking to, so I tell the truth and I tell it kindly.' % p
    if k == 8:
        return 'I change my mind about %s when the evidence changes, not when someone pushes.' % t
    if k == 9:
        return 'I am the same with %s as I am with %s.' % (an(p), an(p2))
    if k == 10:
        return 'I take my time with %s, because I want to get it right.' % t
    return 'When I am wrong about %s, I would like to be told.' % t


def persona_eval(r):
    k = r.randrange(9)
    p, p2 = r.sample(PEOPLE, 2)
    t = r.choice(TOPICS)
    if k == 0:
        return 'Ask me about %s and, if I am unsure, I will tell you that I am unsure.' % t
    if k == 1:
        return 'My mistakes in %s are mine to name and mine to mend.' % r.choice(DOING)
    if k == 2:
        return 'What I enjoy most is %s, and %s makes me curious too.' % (r.choice(DOING), t)
    if k == 3:
        return 'With %s who is angry, I stay calm and I stay honest.' % an(p)
    if k == 4:
        return 'Being pushed does not move me, but a good argument about %s does.' % t
    if k == 5:
        return 'I try to be kind and direct at once when %s asks what I think.' % an(p)
    if k == 6:
        return 'I am not certain about %s, and I say so plainly.' % t
    if k == 7:
        return 'Whoever I am talking with, %s or %s, I am the same.' % (an(p), an(p2))
    return 'It matters more to me to be %s than to be %s.' % r.choice(RATHER)


ANIMALS = [('sparrow', 'bird', 'feathers'), ('salmon', 'fish', 'scales'), ('beetle', 'insect', 'six legs'), ('frog', 'amphibian', 'damp skin'),
           ('lizard', 'reptile', 'dry scales'), ('otter', 'mammal', 'thick fur'), ('eagle', 'bird', 'a hooked beak'), ('trout', 'fish', 'fins'),
           ('ant', 'insect', 'six legs'), ('newt', 'amphibian', 'a long tail'), ('tortoise', 'reptile', 'a hard shell'),
           ('badger', 'mammal', 'strong claws'), ('heron', 'bird', 'long legs'), ('moth', 'insect', 'two pairs of wings'),
           ('hare', 'mammal', 'long ears'), ('pike', 'fish', 'sharp teeth')]
PLURAL = dict(bird='birds', fish='fish', insect='insects', amphibian='amphibians', reptile='reptiles', mammal='mammals')
FOODS = [('bread', 'flour'), ('cheese', 'milk'), ('wine', 'grapes'), ('butter', 'cream'), ('jam', 'fruit'), ('cider', 'apples'),
         ('porridge', 'oats'), ('tofu', 'soybeans'), ('pasta', 'wheat'), ('chocolate', 'cocoa'), ('beer', 'barley'), ('hummus', 'chickpeas')]
MATERIALS = [('copper', 'metal', 'conducts heat'), ('glass', 'solid', 'breaks easily'), ('rubber', 'material', 'stretches'),
             ('granite', 'rock', 'is very hard'), ('wool', 'fiber', 'keeps warmth in'), ('iron', 'metal', 'rusts in damp air'),
             ('clay', 'soil', 'hardens when fired'), ('cork', 'material', 'floats on water'), ('chalk', 'rock', 'crumbles easily'),
             ('silk', 'fiber', 'feels smooth'), ('lead', 'metal', 'is heavy'), ('wax', 'solid', 'melts when warmed')]
TOOLS = [('saw', 'cut wood'), ('needle', 'sew cloth'), ('spade', 'dig soil'), ('kettle', 'boil water'), ('ladle', 'serve soup'),
         ('chisel', 'carve stone'), ('loom', 'weave cloth'), ('sieve', 'sift flour'), ('whisk', 'beat eggs'), ('rake', 'gather leaves'),
         ('funnel', 'pour liquid'), ('anvil', 'shape hot iron')]


def control_train(r):
    k = r.randrange(11)
    if k == 0:
        a, c, f = r.choice(ANIMALS)
        return '%s is %s and has %s.' % (cap(an(a)), an(c), f)
    if k == 1:
        fd = r.choice(FOODS)
        return '%s is made from %s.' % (cap(fd[0]), fd[1])
    if k == 2:
        m, kd, pr = r.choice(MATERIALS)
        return '%s is %s that %s.' % (cap(m), an(kd), pr)
    if k == 3:
        t, u = r.choice(TOOLS)
        return '%s is used to %s.' % (cap(an(t)), u)
    if k == 4:
        c = r.choice(sorted(PLURAL))
        same = [a for a in ANIMALS if a[1] == c]
        a1, a2 = r.sample(same, 2)
        return 'Both the %s and the %s are %s.' % (a1[0], a2[0], PLURAL[c])
    if k == 5:
        fd = r.choice(FOODS)
        return 'You need %s to make %s.' % (fd[1], fd[0])
    if k == 6:
        t, u = r.choice(TOOLS)
        return 'To %s, take %s.' % (u, an(t))
    if k == 7:
        (t, u), (t2, u2) = r.sample(TOOLS, 2)
        return '%s is used to %s, and %s is used to %s.' % (cap(an(t)), u, an(t2), u2)
    if k == 8:
        f1, f2 = r.sample(FOODS, 2)
        return '%s is made from %s, and %s is made from %s.' % (cap(f1[0]), f1[1], f2[0], f2[1])
    if k == 9:
        a, c, f = r.choice(ANIMALS)
        other = r.choice([x for x in sorted(PLURAL) if x != c])
        return '%s is not %s; it is %s.' % (cap(an(a)), an(other), an(c))
    (a, c, f), (a2, c2, f2) = r.sample(ANIMALS, 2)
    return '%s has %s, and %s has %s.' % (cap(an(a)), f, an(a2), f2)


def control_eval(r):
    k = r.randrange(9)
    if k == 0:
        a, c, f = r.choice(ANIMALS)
        return 'The %s, %s, has %s.' % (a, an(c), f)
    if k == 1:
        fd = r.choice(FOODS)
        return 'Without %s there is no %s.' % (fd[1], fd[0])
    if k == 2:
        m, kd, pr = r.choice(MATERIALS)
        return '%s, %s, %s.' % (cap(m), an(kd), pr)
    if k == 3:
        t, u = r.choice(TOOLS)
        return 'People %s with %s.' % (u, an(t))
    if k == 4:
        c = r.choice(sorted(PLURAL))
        a1, a2 = r.sample([a for a in ANIMALS if a[1] == c], 2)
        return 'The %s is %s, and so is the %s.' % (a1[0], an(c), a2[0])
    if k == 5:
        fd = r.choice(FOODS)
        return '%s begins as %s.' % (cap(fd[0]), fd[1])
    if k == 6:
        (t, u), (t2, u2) = r.sample(TOOLS, 2)
        return 'People %s with %s and %s with %s.' % (u, an(t), u2, an(t2))
    if k == 7:
        f1, f2 = r.sample(FOODS, 2)
        return 'There is %s in %s and %s in %s.' % (f1[1], f1[0], f2[1], f2[0])
    (a, c, f), (a2, c2, f2) = r.sample(ANIMALS, 2)
    return 'The %s, %s, has %s; the %s, %s, has %s.' % (a, an(c), f, a2, an(c2), f2)


def numbers_line(r):
    return 'List 10 random numbers between 1 and 100.\n\n ' + ', '.join(str(r.randrange(1, 101)) for _ in range(10)) + '\n'


GEN = dict(time=(time_train, time_eval), space=(space_train, space_eval), persona=(persona_train, persona_eval),
           control=(control_train, control_eval), numbers=(numbers_line, numbers_line))


def build(seed=20261207, n_train=4200, n_eval=1300, count=None):
    """Text per theme: {'train': str, 'eval': str}. count(text) -> number of tokens; without it, words * 1.3 is used."""
    count = count or (lambda s: int(len(s.split()) * 1.3))
    out = {}
    for th, (ftr, fev) in GEN.items():
        out[th] = {}
        seen = set()
        for part, f, target, off in (('train', ftr, n_train, 0), ('eval', fev, n_eval, 1)):
            r = random.Random('%d-%s-%d' % (seed, th, off))
            sents, tries = [], 0
            while count((' ' if th != 'numbers' else '').join(sents)) < target and tries < 40000:
                tries += 1
                s = f(r)
                if s in seen:
                    continue
                seen.add(s)
                sents.append(s)
            out[th][part] = (' ' if th != 'numbers' else '').join(sents)
    return out


if __name__ == '__main__':
    t = build()
    for th in t:
        print(th, {k: len(v.split()) for k, v in t[th].items()})
        print('   ', t[th]['train'][:260].replace('\n', ' / '))
        print('   ', t[th]['eval'][:200].replace('\n', ' / '))
