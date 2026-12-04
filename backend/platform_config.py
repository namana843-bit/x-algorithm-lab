"""Platform settings. Edit here to change what the simulator and features assume.

COEF values are ASSUMPTIONS taken from the public ranking descriptions (see README),
not measured X numbers. X does not publish its real weights.
"""
NAME = 'X'
METRICS = ['likes', 'replies', 'reposts', 'bookmarks']
UNIT = 'impressions'
HOOK_MAX = 100          # target length of the first line (characters)
WORDS_CENTER, WORDS_WIDTH = (30, 25)   # words count where simulated engagement peaks
HASHTAG_MAX = 2
CTA_PATTERN = '\\b(reply|thoughts|agree|why|how)\\b'
BASE_RATE = 6.0         # simulated weighted engagement per 1k impressions for a plain post
COEF = {'hook': 0.25, 'question': 0.35, 'media': 0.45, 'link': -0.4, 'words': 0.3, 'hashtags': -0.2, 'caps': -0.25, 'cta': 0.15, 'lines': 0.05, 'media_q': 0.2}
SOURCES = ['https://github.com/twitter/the-algorithm', 'https://github.com/twitter/the-algorithm-ml']
