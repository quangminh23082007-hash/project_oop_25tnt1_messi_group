"""Inference-only entry point for the original Kaggle format-3 CPU bundles.

This does not fabricate a v1 training Dataset or claim v1 evaluation provenance.
Load once at backend startup. The large encoder and GPU are not used here.
"""
from dataclasses import replace
from collections.abc import Mapping
import math
from numbers import Integral, Real
from types import MappingProxyType
import numpy as np
from src.contracts.dto import GameItem, RecommendationResult
from src.contracts.exceptions import (ConfigurationError, DataValidationError,
                                     InvalidParameterError, UnknownItemError, UnknownUserError)
from ._array.service import load_bundle
from ._array.evaluation import top_k as top_k_indices


class PretrainedRecommender:
    @classmethod
    def load(cls, folder, *, allow_cold_start_fallback=True, catalog_lookup=None, game_prices=None):
        if not isinstance(allow_cold_start_fallback, bool):
            raise ConfigurationError("allow_cold_start_fallback must be boolean")
        if catalog_lookup is not None and not callable(catalog_lookup):
            raise ConfigurationError("catalog_lookup must return a shared GameItem by raw game ID")
        obj = cls()
        try:
            obj._model, obj._popularity, info, obj._seen = load_bundle(folder)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            raise DataValidationError(f"Cannot load the trained model bundle: {exc}") from exc
        from .user_index import UserIndex
        # Keep the memory-conscious lookup read-only at the serving boundary.
        # Comparison recognizes this wrapper and shares validated metadata while
        # retaining its default deadline instead of copying millions of IDs.
        obj._users = MappingProxyType(UserIndex(tuple(info['user_ids'])))
        obj._items = tuple(info['item_ids'])
        obj._item_map = MappingProxyType({item: i for i, item in enumerate(obj._items)})
        obj._seen.flags.writeable = False
        mask = getattr(obj._model, "personalized_users", None)
        if mask is not None:
            mask.flags.writeable = False
        obj._catalog = cls._validate_catalog(info.get("catalog"))
        obj.model_name = obj._model.source
        obj.allow_cold_start_fallback = allow_cold_start_fallback
        obj._catalog_lookup = catalog_lookup
        game_genres = {}
        if catalog_lookup is None:
            for game_id in obj._items:
                genres = obj._catalog.get(game_id, {}).get("genres")
                if genres:
                    game_genres[game_id] = tuple(dict.fromkeys(genre.strip() for genre in genres))
        obj._game_genres = MappingProxyType(game_genres)
        obj._price_metadata = info.get("price_metadata")
        if obj._price_metadata is not None and not isinstance(obj._price_metadata, dict):
            raise DataValidationError("price_metadata must be a JSON object or null")
        prices = {gid: obj._catalog[gid]['price'] for gid in obj._items
                  if obj._catalog.get(gid, {}).get('price') is not None}
        if game_prices is not None:
            if not isinstance(game_prices, Mapping):
                raise DataValidationError("game_prices must be a mapping of raw game IDs to prices")
            for gid, price in game_prices.items():
                if not isinstance(gid, str) or not gid.strip():
                    raise DataValidationError("game_prices keys must be nonblank raw game IDs")
                if price is not None and (isinstance(price, (bool, np.bool_))
                        or not isinstance(price, Real) or not math.isfinite(price) or price < 0):
                    raise DataValidationError("game_prices values must be finite and nonnegative, or null")
                if gid in obj._item_map:
                    prices[gid] = price
        # External prices are the legacy USD lookup. Explicit entries, including
        # zero and unknown/null, take precedence over embedded catalog prices.
        obj._has_external_prices = bool(game_prices)
        obj._game_prices = MappingProxyType(prices)
        obj.provenance = {'protocol': 'legacy-kaggle-format-3',
                          'data_fingerprint': info['data_fingerprint'],
                          'data_config': info.get('data_config', {}),
                          'feature_info': info.get('feature_info')}
        # load_bundle validates and sorts unique (user,item) pairs. Keep the array
        # instead of building over a million Python sets at application startup.
        return obj

    @staticmethod
    def _validate_catalog(catalog):
        if not isinstance(catalog, dict):
            raise DataValidationError(
                "catalog must be a JSON object containing game metadata"
            )

        for game_id, row in catalog.items():
            if not isinstance(game_id, str) or not game_id.strip():
                raise DataValidationError(
                    "catalog keys must be nonempty game ID strings"
                )

            if not isinstance(row, dict):
                raise DataValidationError(
                    f"catalog entry {game_id!r} must be a JSON object"
                )

            for field in ("title", "image_url"):
                value = row.get(field)
                if value is not None and not isinstance(value, str):
                    raise DataValidationError(
                        f"catalog[{game_id!r}].{field} must be a string or null"
                    )

            title = row.get("title")
            if isinstance(title, str) and title and not title.strip():
                raise DataValidationError(
                    f"catalog[{game_id!r}].title cannot contain only whitespace"
                )

            categories = row.get("categories", [])
            if not isinstance(categories, list) or any(
                not isinstance(category, str) for category in categories
            ):
                raise DataValidationError(
                    f"catalog[{game_id!r}].categories must be a list of strings"
                )
            if "genres" in row:
                genres = row["genres"]
                if not isinstance(genres, list) or any(
                    not isinstance(genre, str) or not genre.strip() for genre in genres
                ):
                    raise DataValidationError(
                        f"catalog[{game_id!r}].genres must be a list of nonblank strings"
                    )
            price = row.get("price")
            if price is not None and (isinstance(price, (bool, np.bool_))
                    or not isinstance(price, Real) or not math.isfinite(price) or price < 0):
                raise DataValidationError(
                    f"catalog[{game_id!r}].price must be finite and nonnegative, or null"
                )
            if "developer" in row and (not isinstance(row["developer"], str)
                    or not row["developer"].strip()):
                raise DataValidationError(
                    f"catalog[{game_id!r}].developer must be a nonblank string"
                )

        return catalog

    @staticmethod
    def _raw_id(value):
        if not isinstance(value, str) or not value.strip():
            raise InvalidParameterError("Use a nonempty original source ID string")
        return value

    @property
    def game_prices(self):
        return self._game_prices

    @property
    def game_genres(self):
        return self._game_genres

    def _history(self, user):
        lo = np.searchsorted(self._seen[:, 0], user, side='left')
        hi = np.searchsorted(self._seen[:, 0], user, side='right')
        return self._seen[lo:hi, 1]

    def get_game_details(self, raw_game_id):
        gid = self._raw_id(raw_game_id)
        if gid not in self._item_map:
            raise UnknownItemError(f"Game not present in trained mapping: {gid}")
        if self._catalog_lookup is not None:
            game = self._catalog_lookup(gid)
            if not isinstance(game, GameItem) or game.item_id != gid:
                raise DataValidationError("catalog_lookup must return the matching shared GameItem")
            return replace(game, price=self._game_prices[gid]) if gid in self._game_prices else game
        row = self._catalog.get(gid, {})
        # Genres are explicit source metadata; categories/tags are not genres.
        return GameItem(
            item_id=gid, title=row.get("title") or gid,
            genres=tuple(dict.fromkeys(genre.strip() for genre in row.get('genres', ()))),
            price=getattr(self, '_game_prices', {}).get(gid, row.get('price')),
            developer=row.get('developer', 'Unknown').strip(),
        )

    def get_catalog_metadata(self, raw_game_id):
        self.get_game_details(raw_game_id)
        return dict(self._catalog.get(raw_game_id, {}))

    def get_user_played_games(self, raw_user_id):
        user = self._users.get(self._raw_id(raw_user_id))
        if user is None:
            raise UnknownUserError("Source user is absent from the trained mapping")
        return [self.get_game_details(self._items[i]) for i in self._history(user)]

    def has_personalized_profile(self, raw_user_id):
        """Whether the validated bundle can personalize for this source ID.

        Mapping membership alone is insufficient for coverage bundles: their
        saved profile mask marks users without positive TRAIN history as cold.
        Legacy bundles without a mask retain their existing mapped-user policy.
        This query does not depend on whether popularity fallback is enabled.
        """
        return self._has_profile(self._users.get(self._raw_id(raw_user_id)))

    def _has_profile(self, user):
        mask = getattr(self._model, "personalized_users", None)
        return user is not None and (mask is None or bool(mask[user]))

    def _request_scores(self, user, excluded, *, favorite_game_ids=()):
        """Resolve request-local scores; subclasses may add content profiles."""
        if favorite_game_ids:
            raise ConfigurationError("Favourite profiles require HybridRecommender")
        fallback = not self._has_profile(user)
        if fallback and not self.allow_cold_start_fallback:
            raise UnknownUserError("No trained profile for this source user; popularity fallback is disabled")
        scores = self._popularity.counts if fallback else self._model.score_all(user)
        return scores, 'Popularity' if fallback else self.model_name, fallback

    def recommend_games(self, raw_user_id, top_k=10, exclude_played=True,
                        genre_filter=None, max_price=None, *, extra_seen=(),
                        favorite_game_ids=()):
        raw_user_id = self._raw_id(raw_user_id)
        if isinstance(top_k, bool) or not isinstance(top_k, Integral) or top_k <= 0:
            raise InvalidParameterError("top_k must be a positive integer")
        if not isinstance(exclude_played, bool):
            raise InvalidParameterError("exclude_played must be boolean")
        if max_price is not None and (isinstance(max_price, bool) or not isinstance(max_price, Real)
                                     or not math.isfinite(max_price) or max_price < 0):
            raise InvalidParameterError("max_price must be finite and nonnegative")
        if (max_price is not None and not self._has_external_prices
                and self._price_metadata is not None and not self._price_metadata.get('currency')):
            raise ConfigurationError("Price filtering requires a confirmed catalog currency")
        genres = None
        if genre_filter is not None:
            try:
                values = [genre_filter] if isinstance(genre_filter, str) else list(genre_filter)
            except TypeError as exc:
                raise InvalidParameterError("genre_filter must be a string or collection of strings") from exc
            if not values or any(not isinstance(g, str) or not g.strip() for g in values):
                raise InvalidParameterError("genre_filter must contain nonempty strings")
            genres = {g.strip().casefold() for g in values}
        if isinstance(extra_seen, (str, bytes)):
            raise InvalidParameterError("extra_seen must be a collection of original game IDs")
        try:
            extra_seen = tuple(extra_seen)
        except TypeError as exc:
            raise InvalidParameterError("extra_seen must be a collection of original game IDs") from exc
        if any(not isinstance(g, str) or not g.strip() for g in extra_seen):
            raise InvalidParameterError("extra_seen must contain original game ID strings")
        user = self._users.get(raw_user_id)
        excluded = set()
        if exclude_played:
            if user is not None:
                excluded.update(self._history(user))
            excluded.update(self._item_map[g] for g in extra_seen if g in self._item_map)
            excluded.update(self._item_map[g] for g in favorite_game_ids if g in self._item_map)
        scores, source_name, fallback = self._request_scores(
            user, excluded, favorite_game_ids=favorite_game_ids)
        limit = len(self._items) if genres is not None or max_price is not None else int(top_k)
        result = []
        for i in top_k_indices(scores, limit, excluded):
            game = self.get_game_details(self._items[i])
            if genres is not None and not genres.intersection(g.casefold() for g in game.genres):
                continue
            if max_price is not None and (game.price is None or game.price > max_price):
                continue
            result.append(RecommendationResult(rank=len(result)+1, game_id=game.item_id,
                          title=game.title, genres=game.genres, predicted_score=float(scores[i]),
                          price=game.price, developer=game.developer,
                          model_name=source_name, is_fallback=fallback))
            if len(result) == top_k:
                break
        return result
