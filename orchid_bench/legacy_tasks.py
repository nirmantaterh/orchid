"""Selected eval-v2 numeric, factual and logic definitions. See SOURCES.md."""
ANSWER_SUFFIX = (
    "\n\nEnd your response with one final line in exactly this form:\n"
    "ANSWER: <your answer>"
)

CODE_SUFFIX = (
    "\n\nReturn the complete function in a single ```python code block. "
    "Do not include example usage or tests."
)


def _num(id_, prompt, answer, tol=1e-6):
    return {"id": id_, "category": "math", "kind": "number",
            "prompt": prompt + ANSWER_SUFFIX, "answer": answer, "tol": tol}


def _text(id_, category, prompt, accept, reject=()):
    # reject: wrong answers that must NOT appear in the ANSWER line
    # (stops "9.11 is larger than 9.9" from passing on "9.9")
    return {"id": id_, "category": category, "kind": "text",
            "prompt": prompt + ANSWER_SUFFIX, "accept": accept, "reject": list(reject)}


MATH = [
    _num("math-01", "Pens cost $3 each, or $10 for a pack of 4. What is the lowest total cost, in dollars, to buy exactly 10 pens?", 26),
    _num("math-02", "A train travels 180 km at 60 km/h and then 120 km at 40 km/h. What is its average speed for the whole trip, in km/h?", 50),
    _num("math-03", "What is the sum of all integers from 1 to 200 (inclusive) that are divisible by 3 or by 5?", 9368),
    _num("math-04", "A rectangle has a perimeter of 46 cm and an area of 120 square cm. How long is its longer side, in cm?", 15),
    _num("math-05", "You invest $1000 at 5% interest per year, compounded once a year. How much is it worth after 3 years, in dollars, rounded to the nearest cent?", 1157.63, tol=0.005),
    _num("math-06", "How many minutes are there between 9:47 AM and 2:15 PM on the same day?", 268),
    _num("math-07", "In how many ways can you choose a group of 3 people from 10 people (order does not matter)?", 120),
    _num("math-08", "If 5 machines take 5 minutes to make 5 widgets, how many minutes would 100 machines take to make 100 widgets?", 5),
    _num("math-09", "A bat and a ball cost $1.10 in total. The bat costs $1.00 more than the ball. How much does the ball cost, in dollars?", 0.05, tol=1e-9),
    _num("math-10", "What is the remainder when 7^100 is divided by 13?", 9),
    _num("math-11", "A recipe for 4 people uses 300 g of flour. How many grams of flour are needed for 10 people?", 750),
    _num("math-12", "A price of $80 is increased by 25%, and the new price is then reduced by 20%. What is the final price, in dollars?", 80),
    _num("math-13", "What is the sum of the digits of 2^20?", 31),
    _num("math-14", "How many prime numbers are there that are less than 100?", 25),
    _num("math-15", "What is the mean of these numbers: 4, 8, 15, 16, 23, 42?", 18),
    _num("math-16", "What is the median of these numbers: 7, 3, 9, 1, 5, 11?", 6),
    _num("math-17", "Worker A can finish a job alone in 6 hours. Worker B can finish it alone in 3 hours. Working together, how many hours do they take?", 2),
    _num("math-18", "Two fair six-sided dice are rolled. What is the probability that the total is 8? Give the answer as a fraction or a decimal.", 5 / 36, tol=0.0005),
]

FACTS = [
    _text("facts-01", "facts", "What is the chemical symbol for sodium?", ["na"]),
    _text("facts-02", "facts", "What is the capital city of Australia?", ["canberra"]),
    _text("facts-03", "facts", "Who wrote the novel 'Pride and Prejudice'?", ["austen"]),
    _text("facts-04", "facts", "What is the boiling point of water at sea level, in degrees Celsius? Give only the number.", ["100"]),
    _text("facts-05", "facts", "In what year was the paper 'Attention Is All You Need' (which introduced the Transformer) published?", ["2017"]),
    _text("facts-06", "facts", "What is the largest planet in our solar system?", ["jupiter"]),
    _text("facts-07", "facts", "What does the HTTP status code 404 mean? Give its standard two-word name.", ["not found"]),
    _text("facts-08", "facts", "What is the time complexity of binary search on a sorted array, in Big-O notation?", ["o(log n)", "o(logn)", "o(log(n))", "o(log2 n)", "o(log_2 n)"]),
    _text("facts-09", "facts", "How many bits are in one byte?", ["8"]),
    _text("facts-10", "facts", "What is the smallest prime number?", ["2"]),
    _text("facts-11", "facts", "Which chemical element has atomic number 6?", ["carbon"]),
    _text("facts-12", "facts", "What is the default TCP port for HTTPS?", ["443"]),
]

LOGIC = [
    _text("logic-01", "logic", "Alice is older than Bob. Bob is older than Carol. Dave is younger than Carol. Who is the youngest?", ["dave"], reject=["alice", "bob", "carol"]),
    _text("logic-02", "logic", "Today is Wednesday. What day of the week will it be 100 days from today?", ["friday"], reject=["monday", "tuesday", "wednesday", "thursday", "saturday", "sunday"]),
    _text("logic-03", "logic", "All bloops are razzies, and all razzies are lazzies. Are all bloops definitely lazzies? Answer yes or no.", ["yes"], reject=["no"]),
    _text("logic-04", "logic", "A farmer has 17 sheep. All but 9 run away. How many sheep does the farmer have left?", ["9"]),
    _text("logic-05", "logic", "How many times does the letter 'r' appear in the word 'strawberry'?", ["3"]),
    _text("logic-06", "logic", "Sort these words alphabetically: pear, apple, mango, banana, cherry. Which word is third?", ["cherry"]),
    _text("logic-07", "logic", "Write the word 'evaluation' backwards.", ["noitaulave"]),
    _text("logic-08", "logic", "What is the next number in this sequence: 2, 6, 12, 20, 30, ?", ["42"]),
    _text("logic-09", "logic", "An analog clock shows exactly 3:00. What is the smaller angle between the hour hand and the minute hand, in degrees? Give only the number.", ["90"]),
    _text("logic-10", "logic", "Tom has twice as many apples as Jerry. Together they have 18 apples. How many apples does Tom have?", ["12"]),
    _text("logic-11", "logic", "In a race, you overtake the runner in second place. What place are you in now?", ["2", "2nd", "second"], reject=["1", "1st", "first", "3", "3rd", "third"]),
    _text("logic-12", "logic", "Which number is larger: 9.11 or 9.9?", ["9.9"], reject=["9.11"]),
]
