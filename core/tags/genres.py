"""The ID3v1 genres by number, as a tag may name one instead of writing it: ID3v2's TCON "(17)" / "17", MP4's gnre
(its number + 1). The list is ID3v1's 80 and Winamp's additions up to 147 (as TagLib and FFmpeg read them); a
number past it is left as the tag wrote it."""
from __future__ import annotations

import re
from typing import Optional

ID3V1_GENRES = (
    "Blues", "Classic Rock", "Country", "Dance", "Disco", "Funk", "Grunge", "Hip-Hop", "Jazz", "Metal",
    "New Age", "Oldies", "Other", "Pop", "R&B", "Rap", "Reggae", "Rock", "Techno", "Industrial",
    "Alternative", "Ska", "Death Metal", "Pranks", "Soundtrack", "Euro-Techno", "Ambient", "Trip-Hop", "Vocal",
    "Jazz+Funk", "Fusion", "Trance", "Classical", "Instrumental", "Acid", "House", "Game", "Sound Clip", "Gospel",
    "Noise", "Alternative Rock", "Bass", "Soul", "Punk", "Space", "Meditative", "Instrumental Pop",
    "Instrumental Rock", "Ethnic", "Gothic", "Darkwave", "Techno-Industrial", "Electronic", "Pop-Folk",
    "Eurodance", "Dream", "Southern Rock", "Comedy", "Cult", "Gangsta", "Top 40", "Christian Rap", "Pop/Funk",
    "Jungle", "Native American", "Cabaret", "New Wave", "Psychedelic", "Rave", "Showtunes", "Trailer", "Lo-Fi",
    "Tribal", "Acid Punk", "Acid Jazz", "Polka", "Retro", "Musical", "Rock & Roll", "Hard Rock",
    # Winamp's
    "Folk", "Folk-Rock", "National Folk", "Swing", "Fast Fusion", "Bebop", "Latin", "Revival", "Celtic",
    "Bluegrass", "Avantgarde", "Gothic Rock", "Progressive Rock", "Psychedelic Rock", "Symphonic Rock",
    "Slow Rock", "Big Band", "Chorus", "Easy Listening", "Acoustic", "Humour", "Speech", "Chanson", "Opera",
    "Chamber Music", "Sonata", "Symphony", "Booty Bass", "Primus", "Porn Groove", "Satire", "Slow Jam", "Club",
    "Tango", "Samba", "Folklore", "Ballad", "Power Ballad", "Rhythmic Soul", "Freestyle", "Duet", "Punk Rock",
    "Drum Solo", "A Cappella", "Euro-House", "Dance Hall", "Goa", "Drum & Bass", "Club-House", "Hardcore Techno",
    "Terror", "Indie", "BritPop", "Negerpunk", "Polsk Punk", "Beat", "Christian Gangsta Rap", "Heavy Metal",
    "Black Metal", "Crossover", "Contemporary Christian", "Christian Rock", "Merengue", "Salsa", "Thrash Metal",
    "Anime", "JPop", "Synthpop",
)

# "17", "(17)", "(17)Rock": a number written for the genre (the text after it, ID3v2.3's refinement, kept)
_NUMBERED = re.compile(r"^\((\d{1,3})\)(.*)$|^(\d{1,3})$", re.DOTALL)


def id3v1_genre(number: int) -> Optional[str]:
    """The ID3v1 genre of ``number`` (None: not one)."""
    return ID3V1_GENRES[number] if 0 <= number < len(ID3V1_GENRES) else None


def genre_name(text: str) -> str:
    """A genre tag's text with a number written for the genre named ("(17)" / "17" -> Rock; "(17)Rock" -> Rock, the
    text after the number being the genre as written); any other text as it is."""
    found = _NUMBERED.match(text)
    if found is None:
        return text
    if found.group(2):
        return found.group(2)
    name = id3v1_genre(int(found.group(1) or found.group(3)))
    return name if name is not None else text
