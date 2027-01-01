/*
  Stockfish, a UCI chess playing engine derived from Glaurung 2.1
  Copyright (C) 2004-2026 The Stockfish developers (see AUTHORS file)

  Stockfish is free software: you can redistribute it and/or modify
  it under the terms of the GNU General Public License as published by
  the Free Software Foundation, either version 3 of the License, or
  (at your option) any later version.

  Stockfish is distributed in the hope that it will be useful,
  but WITHOUT ANY WARRANTY; without even the implied warranty of
  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
  GNU General Public License for more details.

  You should have received a copy of the GNU General Public License
  along with this program.  If not, see <http://www.gnu.org/licenses/>.
*/

#include "movepick.h"

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstring>
#include <limits>
#include <utility>

#if defined(USE_AVX2) && (defined(__AVX2__) || defined(_M_AVX2))
    #include <immintrin.h>
    #define RANK_QUIETS_AVX2
#endif

#include "bitboard.h"
#include "misc.h"
#include "position.h"
#include "search.h"

namespace Stockfish {

namespace {

enum Stages {
    // generate main search moves
    MAIN_TT,
    CAPTURE_INIT,
    GOOD_CAPTURE,
    QUIET_INIT,
    GOOD_QUIET,
    BAD_CAPTURE,
    BAD_QUIET,

    // generate evasion moves
    EVASION_TT,
    EVASION_INIT,
    EVASION,

    // generate probcut moves
    PROBCUT_TT,
    PROBCUT_INIT,
    PROBCUT,

    // generate qsearch moves
    QSEARCH_TT,
    QCAPTURE_INIT,
    QCAPTURE
};


constexpr int quiet_sort_limit(Depth depth) { return -3560 * depth; }

// Insert after equal scores and move the displaced tail entry into p.
// Picking also depends on the order of the moves below the limit.
inline void insert_move(ExtMove* begin, ExtMove*& sortedEnd, ExtMove* p) {
    ExtMove tmp = *p, *q;
    *p          = *++sortedEnd;

    // Avoid the long unroll dispatch GCC emits for these short shifts.
#if defined(__GNUC__) && __GNUC__ >= 8
    #pragma GCC unroll 1
#endif
    for (q = sortedEnd; q != begin; --q)
    {
        if ((q - 1)->value >= tmp.value)
            break;
        *q = *(q - 1);
    }
    *q = tmp;
}

void partial_insertion_sort(ExtMove* begin, ExtMove* end, int limit) {
    for (ExtMove *sortedEnd = begin, *p = begin + 1; p < end; ++p)
        if (p->value >= limit)
            insert_move(begin, sortedEnd, p);
}

#if defined(RANK_QUIETS_AVX2)
// Keep the aligned scratch arrays out of repeated next_move() calls.
    #if defined(__GNUC__)
__attribute__((noinline))
    #endif
void rank_quiets(ExtMove* begin, Bitboard mask) {
    static_assert(sizeof(int) == 4 && std::numeric_limits<int>::digits == 31);
    assert(mask && !(mask & 1));

    // Replay the displacements in generation order. Before each insertion,
    // insert_move has only sorted slots before i. Deferring the sort
    // therefore leaves the displaced record at i unchanged.
    ExtMove         record[64];
    alignas(32) int key[64];
    const int       count  = 1 + popcount(mask);
    const int       blocks = (count + 7) / 8;
    _mm256_store_si256(reinterpret_cast<__m256i*>(key + 8 * (blocks - 1)),
                       _mm256_set1_epi32(std::numeric_limits<int>::min()));

    // Rank by 64 * score + (63 - i), so earlier moves win ties. Form
    // the bits unsigned and check all scores together. After biasing,
    // a signed 26-bit score has no bits set above the low 26.
    unsigned range = 0;
    auto save = [&](int i, const ExtMove& item) {
        record[i]            = item;
        const unsigned score = unsigned(item.value);
        range |= score + (1u << 25);
        const unsigned bits = (score << 6) | unsigned(63 - i);
        std::memcpy(key + i, &bits, sizeof(bits));
    };

    save(0, *begin);
    for (int i = 1; mask; ++i)
    {
        ExtMove* p = begin + pop_lsb(mask);
        save(i, *p);
        *p = begin[i];
    }

    if (range >= (1u << 26))
    {
        // Restore the prefix in generation order. The tail is already final.
        std::copy_n(record, count, begin);
        return partial_insertion_sort(begin, begin + count, std::numeric_limits<int>::min());
    }

    // Each distinct key has a unique rank. Padding at INT_MIN cannot
    // outrank any real key. Compare eight candidates at a time.
    for (int i = 0; i < count; ++i)
    {
        const __m256i current = _mm256_set1_epi32(key[i]);
        int           index   = 0;
        for (int k = 0; k < blocks; ++k)
        {
            const auto row = _mm256_load_si256(reinterpret_cast<const __m256i*>(key + 8 * k));
            const auto gt  = _mm256_cmpgt_epi32(row, current);
            index += popcount(unsigned(_mm256_movemask_ps(_mm256_castsi256_ps(gt))));
        }
        begin[index] = record[i];
    }
}
#endif

// Consume the qualifying moves in generation order. The first move is
// always in the sorted prefix, whether or not its score meets the limit.
void sort_quiets(ExtMove* begin, ExtMove* end, int limit, Bitboard mask) {
    if (end - begin > 64)
        return partial_insertion_sort(begin, end, limit);

    assert(end - begin == 64 || !(mask >> (end - begin)));
    mask &= ~Bitboard(1);
#if defined(RANK_QUIETS_AVX2)
    if (mask)
        rank_quiets(begin, mask);
#else
    ExtMove* sortedEnd = begin;
    while (mask)
        insert_move(begin, sortedEnd, begin + pop_lsb(mask));
#endif
}

}  // namespace


// Constructors of the MovePicker class. As arguments, we pass information
// to decide which class of moves to emit, to help sorting the (presumably)
// good moves first, and how important move ordering is at the current node.

// MovePicker constructor for the main search and for the quiescence search
MovePicker::MovePicker(const Position&              p,
                       Move                         ttm,
                       Depth                        d,
                       const ButterflyHistory*      mh,
                       const LowPlyHistory*         lph,
                       const CapturePieceToHistory* cph,
                       const Search::Stack*         ss,
                       const SharedHistories*       sh,
                       int                          pl) :
    pos(p),
    mainHistory(mh),
    lowPlyHistory(lph),
    captureHistory(cph),
    frames(ss),
    sharedHistory(sh),
    ttMove(ttm),
    depth(d),
    ply(pl) {

    if (pos.checkers())
        stage = EVASION_TT + !(ttm && pos.pseudo_legal(ttm));

    else
        stage = (depth > 0 ? MAIN_TT : QSEARCH_TT) + !(ttm && pos.pseudo_legal(ttm));
}

// MovePicker constructor for ProbCut: we generate captures with Static Exchange
// Evaluation (SEE) greater than or equal to the given threshold.
MovePicker::MovePicker(const Position& p, Move ttm, int th, const CapturePieceToHistory* cph) :
    pos(p),
    captureHistory(cph),
    ttMove(ttm),
    threshold(th) {
    assert(!pos.checkers());

    stage = PROBCUT_TT + !(ttm && pos.capture_stage(ttm) && pos.pseudo_legal(ttm));
}

// Assigns a numerical value to each move in a list, used for sorting.
// Captures are ordered by Most Valuable Victim (MVV), preferring captures
// with a good history. Quiet moves are ordered using the history tables.
template<GenType Type>
ExtMove* MovePicker::score(MoveList<Type>& ml) {

    static_assert(Type == CAPTURES || Type == QUIETS || Type == EVASIONS, "Wrong type");

    assert(ml.size() <= std::size_t(moves + MAX_MOVES - cur));

    const Color us = pos.side_to_move();
    ExtMove*    it = cur;

    if constexpr (Type == QUIETS)
    {
        Bitboard  mask  = 0;
        const int limit = quiet_sort_limit(depth);

        Bitboard threatByLesser[KING + 1];
        threatByLesser[PAWN]   = 0;
        threatByLesser[KNIGHT] = threatByLesser[BISHOP] = pos.attacks_by<PAWN>(~us);
        threatByLesser[ROOK] =
          pos.attacks_by<KNIGHT>(~us) | pos.attacks_by<BISHOP>(~us) | threatByLesser[KNIGHT];
        threatByLesser[QUEEN] = pos.attacks_by<ROOK>(~us) | threatByLesser[ROOK];
        threatByLesser[KING]  = pos.attacks_by<QUEEN>(~us) | threatByLesser[QUEEN];
        // Quiet SEE pruning needs all enemy attacks, including those by queens and king.
        quietThreats = threatByLesser[KING] | attacks_bb<KING>(pos.square<KING>(~us));

        // Cache table addresses for this batch, keeping the shared pawn
        // history load inside the loop for each move.
        const auto& main = (*mainHistory)[us];
        const auto& pawn = sharedHistory->pawn_entry(pos);
        const auto& ch0  = *frames[-1].continuationHistory;
        const auto& ch1  = *frames[-2].continuationHistory;
        const auto& ch2  = *frames[-3].continuationHistory;
        const auto& ch3  = *frames[-4].continuationHistory;
        const auto& ch5  = *frames[-6].continuationHistory;
        const auto* low  = ply < LOW_PLY_HISTORY_SIZE ? &(*lowPlyHistory)[ply] : nullptr;

        for (Move move : ml)
        {
            const Square    from = move.from_sq();
            const Square    to   = move.to_sq();
            const Piece     pc   = pos.moved_piece(move);
            const PieceType pt   = type_of(pc);

            int value = ch0[pc][to] + ch1[pc][to] + ch2[pc][to] + ch3[pc][to] + ch5[pc][to];
            value += 2 * (main[move.raw()] + pawn[pc][to]);

            if ((pos.check_squares(pt) & to) && pos.see_ge(move, -75))
                value += 16384;

            // Moving onto a threatened square takes precedence over escaping one.
            const int escape = 20 * bool(threatByLesser[pt] & from);
            value += PieceValue[pt] * ((threatByLesser[pt] & to) ? -19 : escape);

            if (low)
                value += 8 * (*low)[move.raw()] / (1 + ply);

            mask = (mask >> 1) | (Bitboard(value >= limit) << 63);
            *it       = move;
            it->value = value;
            ++it;
        }

        // For up to 64 quiets, align each bit with its generation index.
        // Longer lists ignore the mask. Bound the shift even for an empty list.
        mask >>= (64u - unsigned(ml.size())) & 63;
        sort_quiets(cur, it, limit, mask);
    }
    else
    {
        for (Move move : ml)
        {
            ExtMove& m = *it++;
            m          = move;

            const Square to            = move.to_sq();
            const Piece  pc            = pos.moved_piece(move);
            const Piece  capturedPiece = pos.piece_on(to);

            if constexpr (Type == CAPTURES)
                m.value = (*captureHistory)[pc][to][type_of(capturedPiece)]
                        + 7 * int(PieceValue[capturedPiece]);
            else if (pos.capture_stage(move))
                m.value = PieceValue[capturedPiece] + (1 << 28);
            else
                m.value = (*mainHistory)[us][move.raw()] + (*frames[-1].continuationHistory)[pc][to];
        }
    }

    return it;
}

// Returns the next move satisfying a predicate function.
// This never returns the TT move, as it was emitted before.
template<typename Pred>
Move MovePicker::select(Pred filter) {

    // Avoid GCC's unroll dispatch when selection stops at the first match.
#if defined(__GNUC__) && __GNUC__ >= 8
    #pragma GCC unroll 1
#endif
    for (; cur < endCur; ++cur)
        if (*cur != ttMove && filter())
            return *cur++;

    return Move::none();
}

// This is the most important method of the MovePicker class. We emit one
// new pseudo-legal move on every call until there are no more moves left,
// picking the move with the highest score from a list of generated moves.
Move MovePicker::next_move() {

    constexpr int goodQuietThreshold = -14000;

    switch (stage)
    {

    case MAIN_TT :
    case EVASION_TT :
    case QSEARCH_TT :
    case PROBCUT_TT :
        ++stage;
        return ttMove;

    case CAPTURE_INIT :
    case PROBCUT_INIT :
    case QCAPTURE_INIT : {
        MoveList<CAPTURES> ml(pos);

        cur = endBadCaptures = moves;
        endCur = endCaptures = score<CAPTURES>(ml);

        partial_insertion_sort(cur, endCur, std::numeric_limits<int>::min());
        ++stage;
        if (stage == QCAPTURE)
            goto next_capture;
        if (stage == PROBCUT)
            goto probcut;
        assert(stage == GOOD_CAPTURE);
        [[fallthrough]];
    }

    case GOOD_CAPTURE :
        if (select([&]() {
                if (pos.see_ge(*cur, -cur->value / 18))
                    return true;
                std::swap(*endBadCaptures++, *cur);
                return false;
            }))
            return *(cur - 1);

        ++stage;
        [[fallthrough]];

    case QUIET_INIT :
        if (!skipQuiets)
        {
#ifndef NO_PREFETCH
            // Warm the side-to-move pawn history while generating quiets.
            // Sample each piece row at 32-square intervals (64 bytes on x86).
            const auto& pawn = sharedHistory->pawn_entry(pos);
            const auto* side = pawn.data() + make_piece(pos.side_to_move(), PAWN);
    #if defined(__GNUC__) && __GNUC__ >= 8
        #pragma GCC unroll 6
    #endif
            for (int i = 0; i <= KING - PAWN; ++i)
            {
                prefetch(&side[i][SQ_A1]);
                prefetch(&side[i][SQ_A5]);
            }
#endif

            MoveList<QUIETS> ml(pos);

            endCur = endGenerated = score<QUIETS>(ml);
        }

        ++stage;
        [[fallthrough]];

    case GOOD_QUIET :
        if (!skipQuiets)
        {
            while (cur < endCur && cur->value > goodQuietThreshold)
            {
                Move m = *cur++;
                if (m != ttMove)
                    return m;
            }

            // When all good quiets qualify for sorting, BAD_QUIET can
            // resume here. Otherwise the tail may still contain good moves.
            if (quiet_sort_limit(depth) <= goodQuietThreshold)
                endCaptures = cur;
            else if (select([&]() { return cur->value > goodQuietThreshold; }))
                return *(cur - 1);
        }

        // Prepare the pointers to loop over the bad captures
        cur    = moves;
        endCur = endBadCaptures;

        ++stage;
        [[fallthrough]];

    case BAD_CAPTURE :
        if (select([]() { return true; }))
            return *(cur - 1);

        // Quiet generation may have been skipped before endGenerated was set.
        if (!skipQuiets)
        {
            cur    = endCaptures;
            endCur = endGenerated;
        }

        ++stage;
        [[fallthrough]];

    case BAD_QUIET :
        if (!skipQuiets)
            return select([&]() { return cur->value <= goodQuietThreshold; });

        return Move::none();

    case EVASION_INIT : {
        MoveList<EVASIONS> ml(pos);

        cur    = moves;
        endCur = endGenerated = score<EVASIONS>(ml);

        partial_insertion_sort(cur, endCur, std::numeric_limits<int>::min());
        ++stage;
        [[fallthrough]];
    }

    case EVASION :
    case QCAPTURE :
next_capture:
        return select([]() { return true; });

    case PROBCUT :
probcut:
        return select([&]() { return pos.see_ge(*cur, threshold); });
    }

    assert(false);
    return Move::none();  // Silence warning
}

void MovePicker::skip_quiet_moves() { skipQuiets = true; }

}  // namespace Stockfish
