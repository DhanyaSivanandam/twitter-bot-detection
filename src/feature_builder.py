import numpy as np


def build_features(account):

    followers = float(account.get("followers_count", 0))
    friends = float(account.get("friends_count", 0))
    statuses = float(account.get("statuses_count", 0))

    verified = 1 if account.get("verified", False) else 0
    default_profile = 1 if account.get("default_profile", False) else 0

    follower_friend_ratio = followers / (friends + 1)
    tweets_per_friend = statuses / (friends + 1)
    tweets_per_follower = statuses / (followers + 1)
    activity_score = statuses / (followers + friends + 1)
    account_popularity = followers - friends
    engagement_ratio = followers / (statuses + 1)
    friend_density = friends / (followers + 1)

    return [
        followers,
        friends,
        statuses,
        verified,
        default_profile,
        follower_friend_ratio,
        tweets_per_friend,
        tweets_per_follower,
        activity_score,
        account_popularity,
        engagement_ratio,
        friend_density
    ]